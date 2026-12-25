from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.scripts.campaign.core import (
    CONFIG_NAME,
    EVENT_LOG_NAME,
    IMPLEMENTATIONS,
    campaign_steps,
)
from benchmarks.scripts.runtime.io import sha256_file, write_json
from benchmarks.scripts.workflow import orchestrator
from benchmarks.scripts.workflow.cli import _require_supported_python, _step
from benchmarks.scripts.workflow.matrix import WorkflowMatrixError, load_workflow_matrix
from benchmarks.scripts.workflow.operations import Job
from benchmarks.scripts.workflow.orchestrator import (
    Step,
    WorkflowError,
    WorkflowOptions,
    WorkflowState,
    build_plan,
    run_plan,
)
from benchmarks.scripts.workflow.receipts import _outputs
from tests.unit.benchmarks.campaign.test_campaign import _product_output_report
from tests.unit.benchmarks.diagnostics.evidence import shorten_capture, write_nsight_capture
from tests.unit.benchmarks.quality import test_preflight_tas as preflight_fixtures
from tests.unit.benchmarks.report import test_publish_tuned as tuned_fixtures

ROOT = Path(__file__).resolve().parents[4]
MATRIX_PATH = ROOT / "benchmarks/workflows/canonical.json"


def _targets(plan: tuple[Step, ...]) -> list[str]:
    return [step.operation for step in plan]


def test_canonical_matrix_contains_two_models_and_two_resolutions() -> None:
    matrix = load_workflow_matrix(MATRIX_PATH)

    assert matrix.workload_keys == ("realesrgan", "span")
    assert {workload.key: workload.manifest for workload in matrix.workloads} == {
        "realesrgan": "benchmarks/workloads/realesrgan_x2plus_madrid.json",
        "span": "benchmarks/workloads/liveaction_span_madrid.json",
    }
    assert {workload.key: workload.tuning_contract for workload in matrix.workloads} == {
        "realesrgan": "benchmarks/tuning/candidates.json",
        "span": "benchmarks/tuning/span_candidates.json",
    }
    assert [
        selection.key
        for selection in matrix.select(
            workload_key=None,
            variant_name=None,
        )
    ] == [
        "realesrgan-720p",
        "realesrgan-1080p",
        "span-720p",
        "span-1080p",
    ]


def test_project_goal_covers_complete_selected_matrix_without_competitors() -> None:
    matrix = load_workflow_matrix(MATRIX_PATH)

    plan = build_plan(
        root=ROOT,
        matrix=matrix,
        options=WorkflowOptions(goal="project"),
    )
    targets = _targets(plan)

    assert len(plan) == 17
    assert targets.count("prepare") == 2
    assert targets.count("build-project-engine") == 4
    assert targets.count("run-trtvideo") == 8
    smoke_steps = [step for step in plan if step.key.startswith("smoke:")]
    assert all("--skip-bitrate-validation" in step.job.args for step in smoke_steps)
    assert "build-tas" not in targets
    assert "quality-gates" not in targets


def test_comparative_goal_covers_build_quality_and_campaign() -> None:
    matrix = load_workflow_matrix(MATRIX_PATH)

    plan = build_plan(
        root=ROOT,
        matrix=matrix,
        options=WorkflowOptions(
            goal="comparative",
            workload_key="span",
            variant_name="1080p",
            resume=True,
        ),
    )
    targets = _targets(plan)

    assert len(plan) == 12
    assert "build-vstrt" in targets
    assert "build-tas" in targets
    assert "build-tas-engine" in targets
    assert "quality-gates" in targets
    assert targets[-1] == "run-comparative"
    assert plan[-1].job.profile == "upstream-default"
    assert plan[-1].job.resume


def test_tuned_goal_runs_each_phase_then_verifies_both_model_matrices() -> None:
    matrix = load_workflow_matrix(MATRIX_PATH)

    plan = build_plan(
        root=ROOT,
        matrix=matrix,
        options=WorkflowOptions(goal="tuned"),
    )
    targets = _targets(plan)

    assert len(plan) == 45
    assert targets.count("preflight-tas-quality") == 4
    assert targets.count("run-tuned-sweep") == 4
    assert targets.count("run-tuned-quality") == 4
    assert targets.count("run-tuned-campaign") == 4
    assert targets.count("verify-tuned-matrix") == 2
    first_quality = targets.index("run-tuned-quality")
    last_smoke = max(index for index, step in enumerate(plan) if step.key.startswith("smoke:"))
    preflight_positions = [
        index for index, target in enumerate(targets) if target == "preflight-tas-quality"
    ]
    assert last_smoke < min(preflight_positions)
    assert max(preflight_positions) < targets.index("run-tuned-sweep")
    last_sweep = len(targets) - 1 - targets[::-1].index("run-tuned-sweep")
    first_campaign = targets.index("run-tuned-campaign")
    assert last_sweep < first_quality < first_campaign
    tuned_steps = [step for step in plan if step.key.startswith("tuned:")]
    for step in tuned_steps:
        if step.key.endswith(":realesrgan") or step.key.endswith(":span"):
            continue
        expected_contract = (
            "benchmarks/tuning/span_candidates.json"
            if ":span-" in step.key
            else "benchmarks/tuning/candidates.json"
        )
        assert step.job.contract == expected_contract


def test_diagnostics_goal_runs_all_ceilings_and_one_nsight_trace() -> None:
    matrix = load_workflow_matrix(MATRIX_PATH)

    plan = build_plan(
        root=ROOT,
        matrix=matrix,
        options=WorkflowOptions(goal="diagnostics"),
    )
    targets = _targets(plan)

    assert targets.count("run-trtexec") == 4
    assert targets.count("profile-nsight") == 1
    assert "build-tas" not in targets


def _produce_campaign(step, root, rounds=3):
    (name,) = _outputs(root, step.operation, step.job)
    output = root / name
    tuned = step.operation == "run-tuned-campaign"
    directory = output.parent / "winner-campaign/test" if tuned else output.parent

    def artifact(path):
        write_json(path, {"source": path.name})
        return str(path.relative_to(root)), sha256_file(path)

    execution = {}
    for key, filename in (("config", CONFIG_NAME), ("event_log", EVENT_LOG_NAME)):
        execution[key], execution[f"{key}_sha256"] = artifact(directory / filename)
    product = _product_output_report(root)
    quality, digest = str(product.relative_to(root)), sha256_file(product)
    rows = [{"index": i, "manifests": {}, "manifest_sha256": {}} for i in range(1, rounds + 1)]
    for item in campaign_steps(rounds):
        row = rows[item.round_index - 1]
        who = item.implementation
        row["manifests"][who], row["manifest_sha256"][who] = artifact(
            directory / item.manifest_path
        )
    campaign = directory / "campaign.json"
    write_json(
        campaign,
        {
            "status": "valid",
            "parameters": {"rounds": rounds},
            "rounds": rows,
            "execution": execution,
            "quality": {"product_output": {"report": quality, "sha256": digest}},
        },
    )
    if tuned:
        write_json(
            output,
            {
                "status": "valid",
                "campaign": {
                    "path": str(campaign.relative_to(root)),
                    "sha256": sha256_file(campaign),
                },
            },
        )
    return campaign


def _produce_quality(root, job):
    inference, preprocessing, product = (
        root / name for name in _outputs(root, "quality-gates", job)
    )

    def capture(stage, name):
        directory = inference.parent / stage / name
        directory.mkdir(parents=True, exist_ok=True)
        tensor = directory / "input.f32"
        tensor.write_bytes(b"tensor")
        path = directory / "manifest.json"
        write_json(path, {"artifacts": [{"path": tensor.name, "sha256": sha256_file(tensor)}]})
        return {
            "implementation": IMPLEMENTATIONS[name],
            "capture_manifest_sha256": sha256_file(path),
        }

    reference = capture("production", "trtvideo")
    for path, stage in ((inference, "inference"), (preprocessing, "production")):
        write_json(
            path,
            {"reference": reference, "comparisons": [capture(stage, k) for k in ("vstrt", "tas")]},
        )
    product.parent.mkdir(parents=True, exist_ok=True)
    product.write_bytes(_product_output_report(root).read_bytes())
    return {
        "inference_parity": inference,
        "preprocessing_diagnostic": preprocessing,
        "product_output": product,
    }


def _produce(step, root):
    if step.operation == "run-comparative":
        _produce_campaign(step, root)
        return
    if step.operation == "profile-nsight":
        write_nsight_capture(root, root / step.job.directory("nsight"))
        return
    if step.operation in ("quality-gates", "run-tuned-quality"):
        reports = _produce_quality(root, step.job)
        if step.operation == "run-tuned-quality":
            directory = root / step.job.directory("tuning")
            selection = directory / "selection.json"
            if not selection.exists():
                write_json(
                    selection, {"status": "valid", "disqualifications": {}, "candidates": []}
                )
            links = {
                key: {"path": str(path.relative_to(root)), "sha256": sha256_file(path)}
                for key, path in reports.items()
            }
            write_json(
                directory / "final-quality.json",
                {
                    "status": "valid",
                    "quality": links,
                    "selection": {
                        "path": str(selection.relative_to(root)),
                        "sha256": sha256_file(selection),
                    },
                },
            )
        return
    for name in _outputs(root, step.operation, step.job):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"status": "valid"}')


def test_resume_skips_only_successfully_recorded_steps(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    context = {"goal": "project", "repository_revision": "revision"}
    state = WorkflowState.open(state_path, context=context, resume=False)
    plan = (
        Step(
            key="first",
            label="First",
            operation="run-trtvideo",
            job=Job("manifest", "720p", "engine", "tas"),
        ),
        Step(
            key="second",
            label="Second",
            operation="run-trtexec",
            job=Job("manifest", "720p", "engine", "tas"),
        ),
    )
    executed: list[str] = []

    def execute(command: Step, _cwd: Path) -> None:
        _produce(command, _cwd)
        executed.append(command.key)

    run_plan(
        plan[:1],
        root=tmp_path,
        state=state,
        dry_run=False,
        executor=execute,
    )
    resumed = WorkflowState.open(state_path, context=context, resume=True)
    run_plan(
        plan,
        root=tmp_path,
        state=resumed,
        dry_run=False,
        executor=execute,
    )

    assert executed == ["first", "second"]
    assert resumed.completed_keys == {"first", "second"}


@pytest.mark.parametrize("old", ["partial", "invalid", "valid"])
def test_unjournaled_smoke_is_archived_then_rerun(tmp_path, old):
    plan = build_plan(
        root=tmp_path,
        matrix=load_workflow_matrix(MATRIX_PATH),
        options=WorkflowOptions(
            goal="tuned", workload_key="span", variant_name="720p", resume=True
        ),
    )
    step = next(s for s in plan if s.key.startswith("smoke:"))
    assert next(s.job.resume for s in plan if s.key.startswith("tuned:quality:"))
    (dest,) = step.retry_outputs
    dest.mkdir(parents=True)
    evidence = "log" if old == "partial" else "suite.json"
    (dest / evidence).write_text(old)
    state = WorkflowState.open(tmp_path / "state.json", context={}, resume=False)
    calls = []

    def execute(command, root):
        assert not dest.exists()
        calls.append(command)
        _produce(command, root)

    for dry_run in [True, False, False]:
        run_plan([step], root=tmp_path, state=state, dry_run=dry_run, executor=execute)
    assert calls == [step]
    (saved,) = (dest.parent / ".retries").glob(f"*/{evidence}")
    assert saved.read_text() == old


@pytest.mark.parametrize(
    ("goal", "op", "outputs"),
    [
        ("project", "run-trtvideo", ("trtvideo",)),
        ("comparative", "quality-gates", ("tensor", "product")),
        ("diagnostics", "run-trtexec", ("trtexec",)),
        ("diagnostics", "profile-nsight", ("nsight",)),
    ],
)
def test_resume_preserves_every_unjournaled_output(tmp_path, goal, op, outputs):
    plan = build_plan(
        root=tmp_path,
        matrix=load_workflow_matrix(MATRIX_PATH),
        options=WorkflowOptions(goal, resume=True),
    )
    step = next(s for s in plan if s.operation == op and not s.key.startswith("smoke:"))
    dirs = tuple(tmp_path / step.job.directory(k) for k in outputs)
    assert step.retry_outputs == dirs
    state = WorkflowState.open(tmp_path / "state.json", context={"goal": goal}, resume=False)
    for path in dirs:
        path.mkdir(parents=True)
        (path / "evidence").write_text("interrupted")
    calls = []

    def run(step, root):
        calls.append(step.key)
        for path in dirs:
            assert not path.exists()
            path.mkdir()
            (path / "evidence").write_text("new")
        _produce(step, root)

    run_plan([step], root=tmp_path, state=None, dry_run=True, executor=run)
    for _ in range(2):
        run_plan([step], root=tmp_path, state=state, dry_run=False, executor=run)
    assert calls == [step.key]
    for path in dirs:
        (archived,) = (path.parent / ".retries").glob(f"{path.name}-*/evidence")
        assert archived.read_text() == "interrupted"
        assert (path / "evidence").read_text() == "new"


def test_comparative_workflow_resumes_only_existing_campaign(tmp_path):
    plan = build_plan(
        root=tmp_path,
        matrix=load_workflow_matrix(MATRIX_PATH),
        options=WorkflowOptions("comparative", resume=True),
    )
    steps = [s for s in plan if s.operation == "run-comparative"]
    (tmp_path / steps[0].job.directory("campaign")).mkdir(parents=True)
    calls = []
    run_plan(
        steps,
        root=tmp_path,
        state=WorkflowState(tmp_path / "state.json", {}, []),
        dry_run=False,
        executor=lambda s, root: (calls.append(s.job.resume), _produce(s, root)),
    )
    assert calls == [True, False, False, False]


@pytest.mark.parametrize("operation,rounds", [("run-comparative", 3), ("run-tuned-campaign", 5)])
@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "changed",
        "config",
        "event_log",
        "quality",
        "summary",
        "reference",
        "candidate",
        "stats",
        "log",
        "crop",
    ],
)
def test_campaign_resume_verifies_descendants_before_skip(
    tmp_path, capsys, operation, rounds, fault
):
    step = Step("campaign:test", "campaign", operation, Job("span.json", "720p", "", ""))
    campaign = _produce_campaign(step, tmp_path, rounds)
    journal = tmp_path / "workflow.json"

    def run(resume):
        state = WorkflowState.open(journal, context={}, resume=resume)
        run_plan(
            [step],
            root=tmp_path,
            state=state,
            dry_run=False,
            executor=lambda *_: pytest.fail("unexpected retry") if resume else None,
        )
        return state

    state = run(False)
    assert len(state.completed_steps[0]["receipt"]) == 1
    original = journal.read_bytes()
    run(True)
    assert "SKIP" in capsys.readouterr().out

    report = json.loads(campaign.read_bytes())
    target = tmp_path / report["rounds"][-1]["manifests"]["tas"]
    if fault == "summary":
        target = campaign
    elif fault in ("config", "event_log"):
        target = tmp_path / report["execution"][fault]
    elif fault not in ("missing", "changed"):
        product = tmp_path / report["quality"]["product_output"]["report"]
        quality = json.loads(product.read_bytes())
        candidate = quality["comparisons"][-1]
        targets = {
            "quality": report["quality"]["product_output"]["report"],
            "reference": quality["reference"]["run_manifest"],
            "candidate": candidate["run_manifest"],
            "stats": candidate["metrics"]["psnr"]["stats_path"],
            "log": candidate["metrics"]["ssim"]["ffmpeg_log"],
            "crop": quality["visual_crops"]["vs-mlrt"][-1]["path"],
        }
        target = tmp_path / targets[fault]
    if fault in ("missing", "reference", "stats"):
        target.unlink()
    else:
        target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(WorkflowError, match=r"campaign:test.*" + target.name):
        run(True)
    assert "SKIP" not in capsys.readouterr().out
    assert journal.read_bytes() == original


@pytest.mark.parametrize(
    "fault",
    ["alias", "escape", "missing-hash", "missing-round", "invalid", "quality-hash", "quality-path"],
)
def test_campaign_receipt_rejects_bad_links_before_journaling(tmp_path, fault):
    step = Step("campaign:test", "campaign", "run-comparative", Job("span.json", "720p", "", ""))
    campaign = _produce_campaign(step, tmp_path)
    report = json.loads(campaign.read_bytes())
    row = report["rounds"][0]
    if fault == "alias":
        row["manifests"]["tas"] = row["manifests"]["vstrt"]
    elif fault == "escape":
        row["manifests"]["tas"] = "../manifest.json"
    elif fault == "missing-hash":
        del row["manifest_sha256"]["tas"]
    elif fault == "invalid":
        report["status"] = "invalid"
    elif fault.startswith("quality-"):
        link = report["quality"]["product_output"]
        path = tmp_path / link["report"]
        quality = json.loads(path.read_bytes())
        if fault == "quality-hash":
            del quality["reference"]["run_manifest_sha256"]
        else:
            quality["reference"]["run_manifest"] = "../manifest.json"
        write_json(path, quality)
        link["sha256"] = sha256_file(path)
    else:
        report["rounds"].pop()
    write_json(campaign, report)
    journal = tmp_path / "workflow.json"
    with pytest.raises(WorkflowError, match="campaign:test"):
        run_plan(
            [step],
            root=tmp_path,
            state=WorkflowState(journal, {}, []),
            dry_run=False,
            executor=lambda *_: None,
        )
    assert not journal.exists()


def test_printed_step_replays_custom_matrix_selection(tmp_path, monkeypatch, capsys):
    document = json.loads(MATRIX_PATH.read_text())
    document["workloads"] = [document["workloads"][1]]
    document["workloads"][0]["key"] = "custom"
    document["diagnostics"]["nsight"]["workload"] = "custom"
    matrix = tmp_path / "custom matrix.json"
    matrix.write_text(json.dumps(document))
    plan = build_plan(
        root=tmp_path,
        matrix=load_workflow_matrix(matrix),
        options=WorkflowOptions("project", workload_key="custom", variant_name="720p"),
    )
    run_plan(plan, root=tmp_path, matrix_path=matrix.name, state=None, dry_run=True)
    from benchmarks.scripts.workflow import operations

    calls = []
    monkeypatch.setattr(operations, "run", lambda root, op, job: calls.append((op, job)) or 0)
    for line in capsys.readouterr().out.splitlines():
        if line.startswith("  "):
            assert _step(shlex.split(line)[4:]) == 0
    assert calls == [(step.operation, step.job) for step in plan]


def test_resume_rejects_different_context(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    state = WorkflowState.open(
        state_path,
        context={"goal": "project"},
        resume=False,
    )
    state.complete("build", {"image": "sha256:abc"})

    with pytest.raises(WorkflowError, match="does not match"):
        WorkflowState.open(
            state_path,
            context={"goal": "comparative"},
            resume=True,
        )


def test_launcher_dry_run_works_without_gpu() -> None:
    result = subprocess.run(
        (
            str(ROOT / "benchmarks/bin/run-benchmark.sh"),
            "comparative",
            "--workload",
            "span",
            "--variant",
            "1080p",
            "--dry-run",
        ),
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "matrix: span-1080p" in result.stdout
    assert "quality-gates" in result.stdout
    assert "run-comparative" in result.stdout


def test_workflow_rejects_unsupported_host_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "version_info", (3, 13))

    with pytest.raises(WorkflowError, match=r">=3\.10,<3\.13"):
        _require_supported_python()


def test_canonical_matrix_passes_tas_engine_to_every_selected_stage() -> None:
    matrix = load_workflow_matrix(MATRIX_PATH)
    selection = matrix.select(workload_key="span", variant_name="720p")[0]
    engine = "models/benchmarks/liveaction-span/engines/tas/liveaction_span_720p.engine"
    assert selection.variant.tas_engine == engine
    plan = build_plan(
        root=ROOT,
        matrix=matrix,
        options=WorkflowOptions(goal="tuned", workload_key="span", variant_name="720p"),
    )

    for step in plan:
        if "span-720p" in step.key:
            assert step.job.tas_engine == engine
    preflight = next(step for step in plan if step.operation == "preflight-tas-quality")
    assert preflight.job.profile == "tuned"
    assert preflight.job.contract == "benchmarks/tuning/span_candidates.json"
    assert any(step.operation == "run-tas" for step in plan)


def test_legacy_workflow_matrix_is_rejected(tmp_path: Path) -> None:
    document = json.loads(MATRIX_PATH.read_text())
    document["schema_version"] = 1
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(document))

    with pytest.raises(WorkflowMatrixError, match="Unsupported workflow matrix"):
        load_workflow_matrix(path)


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_workflow_resume_is_rejected_even_with_matching_context(
    tmp_path: Path, version: int
) -> None:
    path = tmp_path / "state.json"
    context = {"goal": "tuned", "participants": ["trtvideo", "vstrt", "tas"]}
    path.write_text(
        json.dumps({"schema_version": version, "context": context, "completed_steps": []})
    )

    with pytest.raises(WorkflowError, match="legacy workflow state"):
        WorkflowState.open(path, context=context, resume=True)


def test_tas_preflight_failure_stops_sweep_and_can_resume(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(orchestrator, "step_receipt", lambda root, op, job, **kwargs: {"mock": op})
    matrix = load_workflow_matrix(MATRIX_PATH)
    plan = build_plan(
        root=ROOT,
        matrix=matrix,
        options=WorkflowOptions(goal="tuned", workload_key="span", variant_name="720p"),
    )
    state_path = tmp_path / "state.json"
    context = {"goal": "tuned"}
    state = WorkflowState.open(state_path, context=context, resume=False)
    attempted: list[str] = []

    def fail_preflight(command: Step, _cwd: Path) -> None:
        target = command.operation
        attempted.append(target)
        if target == "preflight-tas-quality":
            raise subprocess.CalledProcessError(2, command)

    with pytest.raises(subprocess.CalledProcessError):
        run_plan(plan, root=ROOT, state=state, dry_run=False, executor=fail_preflight)

    assert attempted[-1] == "preflight-tas-quality"
    assert "run-tuned-sweep" not in attempted
    resumed = WorkflowState.open(state_path, context=context, resume=True)
    assert "tuned:preflight:span-720p" not in resumed.completed_keys
    attempted.clear()

    def succeed(command: Step, _cwd: Path) -> None:
        attempted.append(command.operation)

    run_plan(plan, root=ROOT, state=resumed, dry_run=False, executor=succeed)

    assert attempted == [
        "preflight-tas-quality",
        "run-tuned-sweep",
        "run-tuned-quality",
        "run-tuned-campaign",
    ]


@pytest.mark.parametrize(
    ("goal", "count", "digest"),
    [
        ("project", 17, "5f8ab079aa35e9df49bd0a3e0e5720b5ba66716d7ca98d257405d422c11de958"),
        ("comparative", 35, "c8b16e8f774f32d69999138f164cafebcf350bebec369f4db5c17533367c6fcf"),
        ("tuned", 45, "0c9816756e6a4147ea08175ae5c61f8d69fc7635b517e54d2d629fbae1133561"),
        ("diagnostics", 18, "648b4804bfc8b699c0816aceeb064f42e2b2ae534b425fa63d6160c0c35308e6"),
    ],
)
def test_workflow_journal_keys_match_original_campaign_order(goal, count, digest):
    steps = build_plan(
        root=ROOT, matrix=load_workflow_matrix(MATRIX_PATH), options=WorkflowOptions(goal)
    )
    assert len(steps) == count
    assert hashlib.sha256("\n".join(step.key for step in steps).encode()).hexdigest() == digest


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_step_rejects_nonfinite_idle_even_in_dry_run(value, capsys):
    with pytest.raises(SystemExit) as exc:
        _step(["run-tas", "--dry-run", f"--idle-seconds={value}"])
    assert exc.value.code == 2 and "--idle-seconds must be finite" in capsys.readouterr().err


@pytest.mark.parametrize("change", ["delete", "edit", "child"])
def test_resume_checks_final_suite_before_any_execution(tmp_path, change):
    step = Step("project:span-720p", "project", "run-trtvideo", Job("span.json", "720p", "", ""))
    suite = tmp_path / step.job.directory("trtvideo") / "suite.json"
    manifest = suite.parent / "run-01" / "manifest.json"

    def produce(step, root):
        manifest.parent.mkdir(parents=True)
        manifest.write_text("{}")
        suite.write_text(
            json.dumps({"status": "valid", "runs": [{"manifest": str(manifest.relative_to(root))}]})
        )

    path = tmp_path / "workflow.json"
    run_plan(
        [step],
        root=tmp_path,
        state=WorkflowState.open(path, context={}, resume=False),
        dry_run=False,
        executor=produce,
    )
    original = path.read_bytes()
    if change == "delete":
        suite.unlink()
    elif change == "edit":
        suite.write_text(suite.read_text() + " ")
    else:
        manifest.write_text('{"status":"invalid"}')
    with pytest.raises(WorkflowError, match=r"project:span-720p.*(suite|manifest).json"):
        run_plan(
            [step],
            root=tmp_path,
            state=WorkflowState.open(path, context={}, resume=True),
            dry_run=False,
            executor=produce,
        )
    assert path.read_bytes() == original


def test_workflow_serializes_writers_and_detects_retagged_images(tmp_path, monkeypatch):
    state = WorkflowState(tmp_path / "state.json", {}, [])
    plan = [Step("build:benchmark", "build", "build", Job("span.json", "720p", "", ""))]
    image_id = "sha256:first"
    monkeypatch.setattr("benchmarks.scripts.runtime.docker.output", lambda *args, **kw: image_id)

    def execute(step, root):
        with pytest.raises(WorkflowError, match="already running"):
            run_plan(plan, root=root, state=state, dry_run=False, executor=execute)

    run_plan(plan, root=tmp_path, state=state, dry_run=False, executor=execute)
    image_id = "sha256:other"
    with pytest.raises(WorkflowError, match="trtvideo:benchmark"):
        run_plan(plan, root=tmp_path, state=state, dry_run=False, executor=execute)


def test_changed_asset_blocks_resume_before_retry_archiving(tmp_path):
    asset = tmp_path / "model.onnx"
    asset.write_bytes(b"original")
    (tmp_path / "workload.json").write_text(json.dumps({"lock_path": "assets.json"}))
    (tmp_path / "assets.json").write_text(
        json.dumps(
            {
                "assets": [
                    {"path": asset.name, "sha256": hashlib.sha256(asset.read_bytes()).hexdigest()}
                ]
            }
        )
    )
    job = Job("workload.json", "720p", "engine", "tas")
    step = Step("assets:span:verify", "verify", "verify", job)
    state = WorkflowState(tmp_path / "state.json", {}, [])
    run_plan([step], root=tmp_path, state=state, dry_run=False, executor=lambda *_: None)
    asset.write_bytes(b"replacement")
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "log").write_text("interrupted")
    retry = Step("project:span", "project", "run-trtvideo", job, (partial,))
    with pytest.raises(WorkflowError, match=r"assets:span:verify.*model.onnx"):
        run_plan(
            [step, retry],
            root=tmp_path,
            state=state,
            dry_run=False,
            executor=lambda *_: pytest.fail("unexpected retry"),
        )
    assert (partial / "log").read_text() == "interrupted"


@pytest.mark.parametrize(
    ("operation", "directory", "child"),
    [
        ("quality-gates", "tensor", "inference/tas/input.f32"),
        ("quality-gates", "tensor", "production/trtvideo/manifest.json"),
        ("quality-gates", "product", "reference"),
        ("run-tuned-quality", "tensor", "production/vstrt/input.f32"),
        ("run-tuned-quality", "product", "product-output-parity.json"),
        ("run-tuned-quality", "product", "reference"),
        ("profile-nsight", "nsight", "trtvideo.sqlite"),
        ("profile-nsight", "nsight", "trtvideo.nsys-rep"),
    ],
)
@pytest.mark.parametrize("change", ["delete", "edit"])
def test_nested_evidence_is_verified_before_first_skip_or_archive(
    tmp_path, capsys, operation, directory, child, change
):
    job = Job("span.json", "1080p", "", "")
    steps = [Step("first", "first", "run-trtvideo", job), Step("second", "second", operation, job)]
    journal = tmp_path / "workflow.json"

    def run(resume):
        run_plan(
            steps,
            root=tmp_path,
            state=WorkflowState.open(journal, context={}, resume=resume),
            dry_run=False,
            executor=(lambda *_: pytest.fail("unexpected retry")) if resume else _produce,
        )

    run(False)
    original = journal.read_bytes()
    assert not list(tmp_path.rglob("*.mp4"))
    run(True)
    assert capsys.readouterr().out.count("SKIP") == 2
    folder = tmp_path / job.directory(directory)
    if child == "reference":
        quality = json.loads((folder / "product-output-parity.json").read_bytes())
        target = tmp_path / quality["reference"]["run_manifest"]
    else:
        target = folder / child
    if change == "delete":
        target.unlink()
    else:
        target.write_bytes(target.read_bytes() + b" ")
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "log").write_text("interrupted")
    steps.append(Step("retry", "retry", "run-trtvideo", job, (partial,)))
    with pytest.raises(WorkflowError, match="second.*" + target.name):
        run(True)
    assert "SKIP" not in capsys.readouterr().out
    assert journal.read_bytes() == original
    assert (partial / "log").read_text() == "interrupted"


@pytest.mark.parametrize(
    "fault", ["frames", "short", "duration", "trace_sha256", "sqlite_sha256", "-wal", "-shm"]
)
def test_incomplete_nsight_cannot_be_journaled(tmp_path, fault):
    job = Job("span.json", "1080p", "", "")
    step = Step("trace", "trace", "profile-nsight", job)
    directory = tmp_path / job.directory("nsight")
    report = write_nsight_capture(tmp_path, directory)
    if fault == "frames":
        report["parameters"]["frames"] = 1
    elif fault == "short":
        shorten_capture(report, adjust_timing=True)
    elif fault == "duration":
        report["profile"]["output_validation"]["observed"]["duration_sec"] = 1.0
    elif fault.endswith("_sha256"):
        del report["artifacts"][fault]
    else:
        (directory / f"trtvideo.sqlite{fault}").write_bytes(b"pending")
    write_json(directory / "manifest.json", report)
    before = {p: p.read_bytes() for p in directory.iterdir()}
    journal = tmp_path / "workflow.json"
    with pytest.raises(WorkflowError, match="trace.*Nsight"):
        run_plan(
            [step],
            root=tmp_path,
            state=WorkflowState(journal, {}, []),
            dry_run=False,
            executor=lambda *_: None,
        )
    assert not journal.exists()
    assert before == {p: p.read_bytes() for p in directory.iterdir()}


tas_evidence = tuned_fixtures.tas_evidence


def test_resume_verifies_promoted_winner_before_any_skip(tmp_path, tas_evidence, capsys):
    job = Job("realesrgan_x2plus_madrid.json", "720p", "", "", profile="tuned")
    (tmp_path / job.manifest).write_bytes(
        (Path("benchmarks/workloads") / job.manifest).read_bytes()
    )
    steps = [
        Step("sweep", "sweep", "run-tuned-sweep", job),
        Step("quality", "quality", "run-tuned-quality", job),
    ]
    directory = tmp_path / job.directory("tuning")
    journal = tmp_path / "workflow.json"

    def run(resume):
        run_plan(
            steps,
            root=tmp_path,
            state=WorkflowState.open(journal, context={}, resume=resume),
            dry_run=False,
            executor=lambda *_: pytest.fail("unexpected retry") if resume else None,
        )

    _, failure = tuned_fixtures.promoted_selection(tas_evidence)
    _produce(steps[1], tmp_path)
    run(False)
    run(True)
    assert capsys.readouterr().out.count("SKIP") == 2
    suite = directory / "candidates/tas/tas-nvdec-nelux/confirmation/performance/suite.json"
    manifest = tmp_path / json.loads(suite.read_bytes())["runs"][0]["manifest"]
    steps.append(Step("next", "next", "run-tuned-campaign", job))
    capture = failure.parent / "inference/tas/manifest.json"
    for target in (failure, capture, directory / "disqualifications.json", suite, manifest):
        original = target.read_bytes()
        target.unlink()
        for change in (None, original + b" "):
            if change is not None:
                target.write_bytes(change)
            with pytest.raises(WorkflowError, match=target.name):
                run(True)
            assert "SKIP" not in capsys.readouterr().out
        target.write_bytes(original)
    steps.pop()
    run(True)
    assert capsys.readouterr().out.count("SKIP") == 2


preflight_context = preflight_fixtures.context


@pytest.mark.parametrize("consumer", [None, "run-tuned-sweep", "run-tuned-quality"])
def test_resume_requires_preflight_video_until_last_consumer(
    tmp_path, preflight_context, monkeypatch, capsys, consumer
):
    args, _ = preflight_context
    preflight_fixtures._runner(monkeypatch, preflight_context)
    preflight_fixtures.preflight.run_preflight(args)
    job = Job("span.json", "720p", "", "")
    steps = [Step("preflight", "preflight", "preflight-tas-quality", job)]
    journal = tmp_path / "workflow.json"
    state = WorkflowState(journal, {}, [])
    run_plan(steps, root=tmp_path, state=state, dry_run=False, executor=lambda *_: None)
    if consumer:
        steps.append(Step("consumer", "consumer", consumer, job))
    video = (
        tmp_path
        / job.directory("tuning")
        / "tas-preflight/tas-cpu-ffmpeg/product-output/trtvideo/run-01/output.mp4"
    )
    raw = video.read_bytes()
    video.unlink()
    for change in (None, raw + b"oops"):
        if change is not None:
            video.write_bytes(change)
        with pytest.raises(WorkflowError, match="preflight.*output.mp4"):
            run_plan(
                steps,
                root=tmp_path,
                state=state,
                dry_run=False,
                executor=lambda *_: pytest.fail("unexpected execution"),
            )
        assert "SKIP" not in capsys.readouterr().out
    video.write_bytes(raw)

    def reached_consumer(step, root):
        assert step.operation == consumer
        raise subprocess.CalledProcessError(2, consumer)

    if consumer:
        with pytest.raises(subprocess.CalledProcessError):
            run_plan(steps, root=tmp_path, state=state, dry_run=False, executor=reached_consumer)
    else:
        run_plan(steps, root=tmp_path, state=state, dry_run=False, executor=reached_consumer)
    assert "SKIP preflight" in capsys.readouterr().out


def test_preflight_resume_checks_shared_controls_without_intermediate_mp4(
    tmp_path, preflight_context, monkeypatch, capsys
):
    args, _ = preflight_context
    preflight_fixtures._runner(monkeypatch, preflight_context, {"tas-cpu-ffmpeg": "inference"})
    report = preflight_fixtures.preflight.run_preflight(args)
    job = Job("span.json", "720p", "", "")
    step = Step("preflight", "preflight", "preflight-tas-quality", job)
    quality = Step("quality", "quality", "run-tuned-quality", job)
    _produce(quality, tmp_path)
    journal = tmp_path / "workflow.json"

    def run(resume):
        run_plan(
            [step, quality],
            root=tmp_path,
            state=WorkflowState.open(journal, context={}, resume=resume),
            dry_run=False,
            executor=lambda *_: pytest.fail("unexpected retry") if resume else None,
        )

    run(False)
    directory = tmp_path / job.directory("tuning")
    for video in directory.rglob("*.mp4"):
        video.unlink()
    run(True)
    assert "SKIP preflight" in capsys.readouterr().out
    owner = report["profiles"]["tas-cpu-ffmpeg"]["result"]
    tensor = (tmp_path / owner["path"]).parent / "tensor-quality/inference/vstrt/output.f32"
    tensor.unlink()
    with pytest.raises(WorkflowError, match="preflight.*output.f32"):
        run(True)
    assert "SKIP" not in capsys.readouterr().out
