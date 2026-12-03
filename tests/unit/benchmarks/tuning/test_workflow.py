from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.scripts.runtime.io import sha256_file
from benchmarks.scripts.tuning import rank, workflow
from benchmarks.scripts.tuning.adaptive import CandidatePoint
from benchmarks.scripts.tuning.contract import load_tuning_contract
from benchmarks.scripts.tuning.resource_limit import ResourceLimitEvidence


def test_quality_resume_reuses_only_verified_successful_stage(tmp_path):
    calls = []
    tensor = tmp_path / "tensor" / "inference-parity.json"
    product = tmp_path / "product" / "product-output-parity.json"

    class Runner:
        def run(self, target, variables, *, accepted_artifact):
            calls.append(target)
            accepted_artifact.parent.mkdir(parents=True)
            if target == "product" and calls.count("product") == 1:
                (accepted_artifact.parent / "log").write_text("interrupted")
                raise workflow.TuningWorkflowError("interrupted")
            accepted_artifact.write_text(
                json.dumps({"document_type": accepted_artifact.stem, "status": "valid"})
            )
            return 0

    def stage(report, resume=False, selection="pair-A"):
        return workflow._quality_stage(
            Runner(),
            report.parent.name,
            {},
            directory=report.parent,
            report=report,
            selection_sha=selection,
            resume=resume,
            verify=lambda: json.loads(report.read_text()),
        )

    assert stage(tensor) == 0
    with pytest.raises(workflow.TuningWorkflowError, match="interrupted"):
        stage(product)
    assert stage(tensor, resume=True) == stage(product, resume=True) == 0
    assert calls == ["tensor", "product", "product"]
    assert next((tmp_path / ".retries").glob("product-*/log")).read_text() == "interrupted"
    with pytest.raises(workflow.TuningWorkflowError, match="selection changed"):
        stage(tensor, resume=True, selection="pair-B")
    tensor.write_text(tensor.read_text() + "\n")
    with pytest.raises(workflow.TuningWorkflowError, match="evidence or selection changed"):
        stage(tensor, resume=True)
    assert calls == ["tensor", "product", "product"]


def test_campaign_resume_starts_untouched_later_stage(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "winner-campaign"

    assert workflow._resume_existing_campaign(campaign_dir, workflow_resume=True) is False


def test_campaign_resume_continues_existing_campaign(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "winner-campaign"
    campaign_dir.mkdir()
    (campaign_dir / "campaign.config.json").write_text("{}\n", encoding="utf-8")

    assert workflow._resume_existing_campaign(campaign_dir, workflow_resume=True) is True


def test_campaign_resume_rejects_partial_directory_without_config(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "winner-campaign"
    campaign_dir.mkdir()

    with pytest.raises(workflow.TuningWorkflowError, match="without its immutable config"):
        workflow._resume_existing_campaign(campaign_dir, workflow_resume=True)


def test_reconnaissance_stops_at_hashed_resource_ceiling(
    tmp_path: Path,
    monkeypatch,
) -> None:
    contract = load_tuning_contract(Path("benchmarks/tuning/candidates.json"))
    paths = workflow.WorkflowPaths.resolve(
        root=tmp_path,
        manifest=tmp_path / "manifest.json",
        sweep_dir=tmp_path / "sweep",
    )

    def measure(*, candidate, **_):
        if candidate.num_streams == 8:
            return ResourceLimitEvidence(
                kind="cuda-out-of-memory",
                suite_path="suite.json",
                run_manifest_path="run-01/manifest.json",
                stderr_path="run-01/warmup.stderr.log",
                stderr_sha256="a" * 64,
            )
        return CandidatePoint(
            candidate=candidate,
            median_fps=10.0,
            relative_spread=0.0,
            suite_path=f"s{candidate.num_streams}/suite.json",
        )

    monkeypatch.setattr(workflow, "_measure_search_candidate", measure)

    points, reason, early_stop, resource_limit = workflow._run_reconnaissance(
        implementation="vstrt",
        contract=contract,
        base=workflow.Job("manifest", "720p", "engine", "tas"),
        paths=paths,
        runner=workflow.StageRunner(paths),
        resume=False,
    )

    assert [point.candidate.num_streams for point in points] == list(range(1, 8))
    assert reason == "resource-ceiling"
    assert early_stop is None
    assert resource_limit == {
        "candidate_id": "vstrt-s8-g0",
        "num_streams": 8,
        "kind": "cuda-out-of-memory",
        "suite": "suite.json",
        "run_manifest": "run-01/manifest.json",
        "stderr": "run-01/warmup.stderr.log",
        "stderr_sha256": "a" * 64,
    }


def _invalid_inference_report(path: Path, error: str) -> None:
    path.write_text(
        json.dumps(
            {
                "comparisons": [
                    {
                        "implementation": "vs-mlrt",
                        "status": "invalid",
                        "errors": [error],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def test_inference_output_failure_can_disqualify_candidate(tmp_path: Path) -> None:
    report = tmp_path / "inference.json"
    _invalid_inference_report(report, "output frame 499: rmse exceeded")

    assert workflow._candidate_failures(report, tensor=True) == {
        "vstrt": "output frame 499: rmse exceeded"
    }


def test_shared_input_failure_aborts_tuning_instead_of_disqualifying_candidates(
    tmp_path: Path,
) -> None:
    report = tmp_path / "inference.json"
    _invalid_inference_report(report, "input frame 499: canonical input tensor differs")

    with pytest.raises(workflow.TuningWorkflowError, match="Shared-input inference"):
        workflow._candidate_failures(report, tensor=True)


def _invalid_product_report(path: Path, *, hashes: tuple[str, str]) -> None:
    path.write_text(
        json.dumps(
            {
                "comparisons": [
                    {
                        "implementation": implementation,
                        "status": "invalid",
                        "output_sha256": output_hash,
                        "errors": ["PSNR below threshold"],
                    }
                    for implementation, output_hash in zip(
                        ("vs-mlrt", "TheAnimeScripter"),
                        hashes,
                        strict=True,
                    )
                ]
            }
        ),
        encoding="utf-8",
    )


def test_identical_invalid_product_outputs_are_a_common_path_failure(
    tmp_path: Path,
) -> None:
    report = tmp_path / "product.json"
    _invalid_product_report(report, hashes=("a" * 64, "a" * 64))

    with pytest.raises(workflow.TuningWorkflowError, match="same invalid MP4.*not evidence"):
        workflow._candidate_failures(report, tensor=False)


def test_distinct_invalid_product_outputs_remain_candidate_specific(
    tmp_path: Path,
) -> None:
    report = tmp_path / "product.json"
    _invalid_product_report(report, hashes=("a" * 64, "b" * 64))

    assert workflow._candidate_failures(report, tensor=False) == {
        "vstrt": "PSNR below threshold",
        "tas": "PSNR below threshold",
    }


@pytest.mark.parametrize("tensor", [False, True])
def test_failure_classification_uses_one_snapshot(tensor, monkeypatch):
    snapshots = iter(
        [
            {
                "comparisons": [
                    {
                        "implementation": "vs-mlrt",
                        "status": "invalid",
                        "errors": ["output frame 1: rmse"],
                    }
                ]
            }
        ]
    )
    monkeypatch.setattr(workflow, "_load_json", lambda _: next(snapshots))
    assert workflow._candidate_failures(Path("report.json"), tensor=tensor) == {
        "vstrt": "output frame 1: rmse",
    }


@pytest.mark.parametrize("tensor", [False, True])
def test_failed_gate_without_candidate_evidence_is_fatal(tmp_path, tensor):
    report = tmp_path / "empty.json"
    report.write_text('{"comparisons": []}')
    with pytest.raises(workflow.TuningWorkflowError, match="without a candidate-specific failure"):
        workflow._candidate_failures(report, tensor=tensor)


def _paths(tmp_path: Path) -> workflow.WorkflowPaths:
    return workflow.WorkflowPaths.resolve(
        root=tmp_path,
        manifest=Path("manifest.json"),
        sweep_dir=Path("sweep"),
    )


def _preflight(contract):
    return {
        candidate.candidate_id: {"status": "valid"}
        for candidate in contract.for_implementation("tas")
    }


def test_graph_probes_only_stable_candidates_and_can_return_oom(tmp_path, monkeypatch):
    contract = load_tuning_contract(Path("benchmarks/tuning/candidates.json"))
    points = [
        CandidatePoint(contract.make_candidate("vstrt", n), 10 + n, 0, "suite.json")
        for n in (1, 2, 3)
    ]

    def measure(*, candidate, allow_resource_limit=False, **_):
        if candidate.cuda_graph:
            assert allow_resource_limit and candidate.num_streams == 2
            return ResourceLimitEvidence("cuda-out-of-memory", "suite", "manifest", "log", "a" * 64)
        return CandidatePoint(
            candidate,
            10 + candidate.num_streams,
            0.1 if candidate.num_streams == 3 else 0,
            "suite.json",
        )

    monkeypatch.setattr(workflow, "_measure_search_candidate", measure)
    paths = _paths(tmp_path)
    confirmed, graph, limit = workflow._run_confirmation(
        implementation="vstrt",
        reconnaissance=points,
        contract=contract,
        base=workflow.Job("manifest", "720p", "engine", "tas"),
        paths=paths,
        runner=workflow.StageRunner(paths),
        resume=True,
    )
    assert len(confirmed) == 3
    assert graph.candidate_id == limit["candidate_id"] == "vstrt-s2-g1"
    assert limit["kind"] == "cuda-out-of-memory"


def test_tas_search_exhausts_grid_then_confirms_best_three(tmp_path, monkeypatch) -> None:
    contract = load_tuning_contract(Path("benchmarks/tuning/candidates.json"))
    paths = _paths(tmp_path)
    calls = []
    speeds = dict(
        zip(
            [candidate.candidate_id for candidate in contract.for_implementation("tas")],
            [100, 90, 80, 70],
            strict=True,
        )
    )

    def measure(*, candidate, stage, policy, **_):
        calls.append((candidate.candidate_id, stage, policy.initial_runs))
        return CandidatePoint(candidate, speeds[candidate.candidate_id], 0, "suite.json", 1000, 1)

    monkeypatch.setattr(workflow, "_measure_search_candidate", measure)
    points, limits = workflow._run_tas_reconnaissance(
        contract=contract,
        preflight=_preflight(contract),
        base=workflow.Job("manifest", "720p", "engine", "tas"),
        paths=paths,
        runner=workflow.StageRunner(paths),
        resume=False,
    )
    confirmed, graph, graph_limit = workflow._run_confirmation(
        implementation="tas",
        reconnaissance=points,
        contract=contract,
        base=workflow.Job("manifest", "720p", "engine", "tas"),
        paths=paths,
        runner=workflow.StageRunner(paths),
        resume=False,
    )
    assert not limits
    assert graph is None
    assert graph_limit is None
    assert len(points) == 4
    assert [point.candidate.candidate_id for point in confirmed] == list(speeds)[:3]
    assert [count for _, stage, count in calls if stage == "reconnaissance"] == [1] * 4
    assert [count for _, stage, count in calls if stage == "confirmation"] == [3] * 3


def test_tas_oom_excludes_only_affected_io_configuration(tmp_path, monkeypatch) -> None:
    contract = load_tuning_contract(Path("benchmarks/tuning/candidates.json"))
    paths = _paths(tmp_path)
    calls = []

    def measure(*, candidate, **_):
        calls.append(candidate.candidate_id)
        if candidate.writer == "ffmpeg":
            return ResourceLimitEvidence("cuda-out-of-memory", "suite", "run", "log", "a" * 64)
        return CandidatePoint(candidate, 100, 0, "suite.json", 1000, 1)

    monkeypatch.setattr(workflow, "_measure_search_candidate", measure)
    points, limits = workflow._run_tas_reconnaissance(
        contract=contract,
        preflight=_preflight(contract),
        base=workflow.Job("manifest", "720p", "engine", "tas"),
        paths=paths,
        runner=workflow.StageRunner(paths),
        resume=False,
    )
    assert len(calls) == 4
    assert len(points) == 2
    assert [entry["candidate_id"] for entry in limits] == ["tas-cpu-ffmpeg", "tas-nvdec-ffmpeg"]
    assert (
        limits[0]["execution_profile"] == contract.candidate("tas-cpu-ffmpeg").execution_profile()
    )


def test_tas_thermal_failure_aborts_instead_of_skipping_candidate(tmp_path, monkeypatch) -> None:
    paths = _paths(tmp_path)
    contract = load_tuning_contract(Path("benchmarks/tuning/candidates.json"))

    def measure(**_):
        raise workflow.TuningWorkflowError("Invalid throttle reasons observed: sw_thermal_slowdown")

    monkeypatch.setattr(workflow, "_measure_search_candidate", measure)
    with pytest.raises(workflow.TuningWorkflowError, match="sw_thermal_slowdown"):
        workflow._run_tas_reconnaissance(
            contract=contract,
            preflight=_preflight(contract),
            base=workflow.Job("manifest", "720p", "engine", "tas"),
            paths=paths,
            runner=workflow.StageRunner(paths),
            resume=True,
        )


def test_tas_job_and_cli_engine_are_native(tmp_path, monkeypatch) -> None:
    paths = _paths(tmp_path)
    contract = load_tuning_contract(Path("benchmarks/tuning/candidates.json"))
    base = workflow._base_job(
        paths,
        variant="720p",
        engine=tmp_path / "model.engine",
        tas_engine=tmp_path / "tas.engine",
        gpu_id=0,
    )
    variables = workflow._candidate_job(contract.candidate("tas-nvdec-nelux"), base)
    assert variables.manifest == "manifest.json" and variables.variant == "720p"
    assert variables.engine == "model.engine" and variables.tas_engine == "tas.engine"
    assert variables.profile == "tuned" and variables.gpu_id == 0
    assert variables.tas_args == ("--decode-method", "nvdec", "--writer", "nelux")

    def sweep(options):
        assert isinstance(options, workflow.TuningOptions)
        assert options.tas_engine == Path("tas.engine")
        assert options.contract == Path("benchmarks/tuning/candidates.json")
        assert options.resume is True
        return {
            "document_type": "test",
            "status": "valid",
            "workload_id": "test",
            "variant": "720p",
        }

    monkeypatch.setattr(workflow, "run_sweep", sweep)
    monkeypatch.setattr(
        workflow.sys,
        "argv",
        [
            "workflow",
            "sweep",
            "--manifest",
            "manifest.json",
            "--variant",
            "720p",
            "--engine",
            "model.engine",
            "--tas-engine",
            "tas.engine",
            "--sweep-dir",
            "sweep",
            "--resume",
        ],
    )
    workflow.main()


def test_legacy_resume_rejected_before_any_work(tmp_path) -> None:
    path = tmp_path / "search-state.json"
    path.write_text(json.dumps({"schema_version": 2}))
    with pytest.raises(workflow.TuningWorkflowError, match="read-only"):
        workflow._verify_resume_schema(tmp_path)


@pytest.mark.parametrize("excluded", [None, "tas-nvdec-nelux"])
def test_sweep_starts_with_only_preflight_then_rejects_changed_resume(
    tmp_path, monkeypatch, excluded
) -> None:
    contract_path = tmp_path / "contract.json"
    contract_path.write_bytes(Path("benchmarks/tuning/candidates.json").read_bytes())
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(Path("benchmarks/workloads/realesrgan_x2plus_madrid.json").read_bytes())
    for name in ("engine", "tas.engine"):
        (tmp_path / name).write_bytes(b"engine")
    preflight = tmp_path / "sweep/tas-preflight/preflight.json"
    preflight.parent.mkdir(parents=True)
    preflight.write_text("{}")
    contract = load_tuning_contract(contract_path)
    report = {
        "identity": {
            "workload_id": json.loads(manifest.read_text())["id"],
            "variant": "720p",
            "files": {
                key: {"sha256": sha256_file(path)}
                for key, path in (
                    ("engine", tmp_path / "engine"),
                    ("tas_engine", tmp_path / "tas.engine"),
                    ("workload_manifest", manifest),
                )
            },
        },
        "profiles": {
            c.candidate_id: {
                "execution_profile": c.execution_profile(),
                "status": "disqualified" if c.candidate_id == excluded else "valid",
                "evidence": {"inference": {}, "preprocessing": {}},
            }
            for c in contract.for_implementation("tas")
        },
    }
    monkeypatch.setattr(rank, "load_preflight_report", lambda *a, **k: report)
    monkeypatch.setattr(
        workflow, "_run_reconnaissance", lambda **k: ([], "range-exhausted", None, None)
    )
    monkeypatch.setattr(workflow, "_run_tas_reconnaissance", lambda **k: ([], []))
    monkeypatch.setattr(workflow, "_run_confirmation", lambda **k: ([], None, None))
    monkeypatch.setattr(
        workflow,
        "write_selection",
        lambda **k: {
            "status": "valid",
            "winners": {
                "vstrt": {"candidate_id": "vstrt-s1-g0"},
                "tas": {"candidate_id": "tas-cpu-ffmpeg"},
            },
        },
    )
    args = workflow.build_parser().parse_args(
        [
            "sweep",
            "--root",
            str(tmp_path),
            "--contract",
            "contract.json",
            "--manifest",
            "manifest.json",
            "--variant",
            "720p",
            "--engine",
            "engine",
            "--tas-engine",
            "tas.engine",
            "--sweep-dir",
            "sweep",
        ]
    )
    assert workflow.run_sweep(args)["status"] == "valid"
    state = json.loads((tmp_path / "sweep/search-state.json").read_text())
    assert state["schema_version"] == 3
    assert state["implementations"]["tas"] == {
        "completion_reason": "grid-exhausted",
        "resource_limits": [],
        "quality_exclusions": [excluded] if excluded else [],
        "reconnaissance": [],
        "shortlist": [],
        "confirmation": [],
    }
    args.resume = True
    preflight.write_text("{}\n")
    with pytest.raises(workflow.TuningWorkflowError, match="preflight changed"):
        workflow.run_sweep(args)
