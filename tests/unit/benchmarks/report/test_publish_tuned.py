import hashlib
import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest

from benchmarks.scripts.campaign.core import (
    CONFIG_NAME,
    EVENT_LOG_NAME,
    IMPLEMENTATIONS,
    ROUND_ORDERS,
    CampaignConfig,
    write_campaign_config,
)
from benchmarks.scripts.campaign.results import summarize_rounds
from benchmarks.scripts.contracts.manifest import extract_run_identity
from benchmarks.scripts.quality.model_space import TensorArtifact, write_capture_manifest
from benchmarks.scripts.quality.preflight_tas import PROFILES, VSTRT_PROFILE
from benchmarks.scripts.quality.product_output import ProductOutputThresholds
from benchmarks.scripts.report.publish_tuned import (
    CANONICAL_WORKLOADS,
    EvidenceSource,
    PublicationError,
    _identity_interpretation,
    _intra_session_reproducibility,
    _optional_max,
    _optional_min,
    _run_observations,
    _tensor_set_digest,
    _workloads_for_source,
    build_document,
)
from benchmarks.scripts.runtime.suite import compute_suite_statistics
from benchmarks.scripts.tuning import workflow
from benchmarks.scripts.tuning.adaptive import CandidatePoint, resource_medians, shortlist
from benchmarks.scripts.tuning.contract import TasCandidate, TuningContract
from benchmarks.scripts.tuning.matrix import verify_matrix
from benchmarks.scripts.tuning.rank import InferenceEvidence, replay_tuned_search
from tests.unit.benchmarks.video_evidence import (
    SDR_CONVERSION,
    add_tas_evidence,
    cpu_usage,
    measured_stage,
    monotonic_events,
    telemetry,
    tensors,
    winner_reports,
    write_campaign_events,
)
from tests.unit.benchmarks.video_evidence import stage as video_stage


def test_tensor_set_digest_is_order_independent() -> None:
    artifacts = [
        {"stage": "output", "frame_index": 1, "sha256": "b" * 64},
        {"stage": "input", "frame_index": 0, "sha256": "a" * 64},
    ]
    payload = f"input\t0\t{'a' * 64}\noutput\t1\t{'b' * 64}\n"
    expected = hashlib.sha256(payload.encode()).hexdigest()

    assert _tensor_set_digest({"artifacts": artifacts}) == expected
    assert _tensor_set_digest({"artifacts": list(reversed(artifacts))}) == expected


def test_evidence_source_maps_only_canonical_paths(tmp_path: Path) -> None:
    source = EvidenceSource(tmp_path)
    evidence = tmp_path / "workload" / "selection.json"

    assert source.canonical(evidence) == (
        "artefacts/benchmarks/comparative/tuning/workload/selection.json"
    )
    assert source.resolve(source.canonical(evidence)) == evidence

    with pytest.raises(PublicationError, match="escapes tuned evidence"):
        source.resolve("artefacts/benchmarks/project/suite.json")


def test_publication_requires_complete_canonical_media_contract(tmp_path: Path) -> None:
    for base in {item[0] for item in CANONICAL_WORKLOADS}:
        (tmp_path / f"{base}-matrix.json").write_text("{}\n", encoding="utf-8")

    assert _workloads_for_source(EvidenceSource(tmp_path)) == CANONICAL_WORKLOADS


def test_publication_rejects_incomplete_canonical_media_contract(tmp_path: Path) -> None:
    (tmp_path / "realesrgan_x2plus_madrid-matrix.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(PublicationError, match="complete canonical Madrid matrix"):
        _workloads_for_source(EvidenceSource(tmp_path))


def test_identity_interpretation_does_not_overclaim_mixed_outputs() -> None:
    identities = [
        {
            "candidate_tensor_sha256_sets_identical": True,
            "candidate_mp4_sha256_identical": True,
        },
        {
            "candidate_tensor_sha256_sets_identical": False,
            "candidate_mp4_sha256_identical": False,
        },
    ]

    interpretation = _identity_interpretation(identities)

    assert "reported per workload" in interpretation
    assert "quality gates pass" in interpretation


def test_run_observations_summarize_all_campaign_rounds() -> None:
    runs = [
        {
            "measured": {
                "metrics": {
                    "nvml": {
                        "temperature": {"peak_c": temp},
                        "power": {"power_cap_observed": capped},
                        "throttle_reasons": reasons,
                    }
                }
            }
        }
        for temp, capped, reasons in ((54, False, ["gpu_idle"]), (58, True, ["sw_power_cap"]))
    ]
    assert _run_observations(runs) == {
        "peak_temperature_c": 58,
        "power_cap_observed": True,
        "throttle_reasons": ["gpu_idle", "sw_power_cap"],
    }


@pytest.mark.parametrize("external", ("vsgan", "tas"))
def test_intra_session_reproducibility_compares_selected_external_profiles(external: str) -> None:
    selection = {
        "winners": {
            "vstrt": {"median_fps": 10.0},
            external: {"median_fps": 20.0},
        }
    }
    campaign = {
        "implementations": {
            "vstrt": {"statistics": {"median_fps": 10.04}},
            external: {"statistics": {"median_fps": 19.96}},
        }
    }

    result = _intra_session_reproducibility(selection, campaign)

    assert result["max_absolute_delta_percent"] == pytest.approx(0.4)
    assert [item["implementation"] for item in result["comparisons"]] == ["vstrt", external]


def test_evidence_source_rejects_relative_traversal(tmp_path: Path) -> None:
    with pytest.raises(PublicationError, match="escapes tuned evidence"):
        EvidenceSource(tmp_path).resolve("artefacts/benchmarks/comparative/tuning/../private.json")


def write_json(path: Path, value: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def artifact(source: EvidenceSource, path: Path) -> dict[str, str]:
    return {
        "path": source.canonical(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def refresh_campaign_hash(source: EvidenceSource, path: Path) -> None:
    for matrix_path in source.root.glob("*-matrix.json"):
        matrix = json.loads(matrix_path.read_text())
        for entry in matrix["variants"].values():
            if entry["campaign"]["path"] == source.canonical(path):
                entry["campaign"] = artifact(source, path)
                write_json(matrix_path, matrix)


def reseal_selection(source, directory):
    """Update outer digests so a test exercises the semantic checks underneath."""
    base, variant = directory.name.rsplit("-", 1)
    matrix_path = source.root / f"{base}-matrix.json"
    matrix = json.loads(matrix_path.read_text())
    entry = matrix["variants"][variant]
    entry["search_state"] = artifact(source, directory / "search-state.json")
    path = directory / "selection.json"
    selection = json.loads(path.read_text())
    selection["search"].update(entry["search_state"])
    for key in ("reconnaissance", "candidates"):
        for candidate in selection[key]:
            evidence = candidate["evidence"]
            suite_path = source.resolve(evidence["suite"])
            evidence["suite_sha256"] = artifact(source, suite_path)["sha256"]
            evidence["run_sha256"] = [
                artifact(source, source.resolve(run["manifest"]))["sha256"]
                for run in json.loads(suite_path.read_text())["runs"]
            ]
    entry["selection"] = artifact(source, write_json(path, selection))
    entry["winners"] = selection["winners"]
    write_json(matrix_path, matrix)


def reseal_campaign(source, manifest):
    path = manifest.parents[3] / "campaign.json"
    campaign = json.loads(path.read_text())
    for row in campaign["rounds"]:
        for name, reference in row["manifests"].items():
            row["manifest_sha256"][name] = artifact(source, source.resolve(reference))["sha256"]
    refresh_campaign_hash(source, write_json(path, campaign))


def performance_run(params, fps, variant):
    frames = params["frames"]
    wall = frames / fps
    measured = measured_stage(frames, bitrate=params["bitrate_validation"], variant=variant)
    measured["validation"]["observed"]["video_bitrate_bps"] = params["encoder"][
        "target_bitrate_bps"
    ]
    measured["metrics"] = {
        "processed_frames": frames,
        "wall_time_sec": wall,
        "end_to_end_fps": fps,
        "lifecycle": {
            "clock": "time.perf_counter_ns",
            "boundary_contract": "test",
            "startup_sec": 1,
            "steady_state_frame_loop_sec": wall - 2,
            "finalize_mux_sec": 1,
            "total_sec": wall,
        },
        "cpu": cpu_usage(wall, cores=1.5, count=12),
        "nvml": telemetry(wall, frames=frames),
    }
    return {
        "status": "valid",
        "errors": [],
        "parameters": params,
        "reproducibility": {"publishable": True, "errors": []},
        "warmup": video_stage(params["warmup_frames"], variant=variant),
        "measured": measured,
    }


def _tas_runtime(run, identity):
    implementation = json.loads(Path("benchmarks/implementations.json").read_text())[
        "implementations"
    ]["tas"]
    add_tas_evidence(
        run,
        revision=identity["tas_revision"],
        adapter=identity["adapter_sha256"],
        versions={
            **{
                key: implementation[f"{key}_version"]
                for key in ("python", "torch", "tensorrt", "nelux")
            },
            "ffmpeg": "8",
        },
    )


def tuning_run(identity, implementation, profile, policy, fps, index=1):
    variant = identity["variant"]
    parameters = {
        **profile,
        "frames": policy.measured_frames,
        "warmup_frames": policy.warmup_frames,
        "bitrate_validation": policy.bitrate_validation,
        "encoder": {"target_bitrate_bps": 35_000_000 if variant == "720p" else 60_000_000},
        "nvml_sample_interval_ms": 100,
    }
    run = {
        **performance_run(parameters, fps, variant),
        "product": IMPLEMENTATIONS[implementation],
        "workload_id": identity["workload_id"],
        "variant": variant,
        "benchmark_contract_version": 2,
        "run_index": index,
        "assets": identity["files"],
        "environment": {
            **identity["environment"],
            "image": {
                "id": implementation,
                "repository_revision": identity["repository_revision"],
                "source_dirty": "0",
            },
        },
    }
    run["measured"]["output"]["sha256"] = hashlib.sha256(implementation.encode()).hexdigest()
    if implementation == "trtvideo":
        run["measured"]["metrics"]["lifecycle"]["sdr_conversion"] = SDR_CONVERSION
    if implementation == "tas":
        _tas_runtime(run, identity)
    return run


def candidate_suite(source, directory, identity, candidate, stage, policy, values):
    parent = directory / "candidates" / candidate.implementation / candidate.candidate_id
    parent = parent / stage / "performance"
    entries, runs = [], []
    for index, fps in enumerate(values, 1):
        run = tuning_run(
            identity, candidate.implementation, candidate.execution_profile(), policy, fps, index
        )
        runs.append(run)
        path = write_json(parent / f"run-{index:02d}/manifest.json", run)
        entries.append(
            {
                "index": index,
                "status": "valid",
                "manifest": source.canonical(path),
                "end_to_end_fps": policy.measured_frames
                / run["measured"]["metrics"]["wall_time_sec"],
            }
        )
    statistics = compute_suite_statistics([entry["end_to_end_fps"] for entry in entries])
    path = write_json(
        parent / "suite.json",
        {
            "workload_id": identity["workload_id"],
            "variant": identity["variant"],
            "benchmark_contract_version": 2,
            "status": "unstable"
            if statistics["relative_spread"] > policy.max_relative_spread
            else "valid",
            "parameters": {**candidate.execution_profile(), **policy.suite_parameters()},
            "runs": entries,
            "statistics": statistics,
        },
    )
    vram, cpu = resource_medians(runs) if isinstance(candidate, TasCandidate) else (None, None)
    return CandidatePoint(
        candidate,
        statistics["median_fps"],
        statistics["relative_spread"],
        source.canonical(path),
        vram,
        cpu,
    )


def search_implementations(source, directory, identity, tuning):
    search = tuning.search
    states = {}
    for name, speeds in (
        ("vstrt", {"vstrt-s1-g0": 9, "vstrt-s2-g0": 8, "vstrt-s3-g0": 7, "vstrt-s8-g0": 6}),
        ("tas", dict(zip(PROFILES, (7, 8, 9, 10), strict=True))),
    ):
        reconnaissance = [
            candidate_suite(
                source,
                directory,
                identity,
                tuning.candidate(key),
                "reconnaissance",
                search.reconnaissance,
                [speed],
            )
            for key, speed in speeds.items()
        ]
        ids = [
            point.candidate_id for point in shortlist(reconnaissance, size=search.shortlist_size)
        ]
        if name == "vstrt":
            completion = {
                "completion_reason": "decline-confirmed",
                "early_stop_after_streams": 3,
                "resource_limit": None,
                "cuda_graph_probe": "vstrt-s1-g1",
            }
            speeds["vstrt-s1-g1"] = 8
        else:
            completion = {
                "completion_reason": "grid-exhausted",
                "resource_limits": [],
                "quality_exclusions": [],
            }
        confirmations = [*ids, "vstrt-s1-g1"] if name == "vstrt" else ids
        states[name] = {
            **completion,
            "reconnaissance": [point.as_dict() for point in reconnaissance],
            "shortlist": ids,
            "confirmation": [
                candidate_suite(
                    source,
                    directory,
                    identity,
                    tuning.candidate(key),
                    "confirmation",
                    search.confirmation,
                    [speeds[key]] * search.confirmation.initial_runs,
                ).as_dict()
                for key in confirmations
            ],
        }
    return states


def preflight_reports(source, directory, workload, identity, profile, controls, policy):
    profiles = {"vstrt": VSTRT_PROFILE, "tas": profile}
    reports = winner_reports(
        workload, identity["variant"], profiles, identity["repository_revision"], {}
    )
    evidence = {}
    for name, kind in (
        ("inference", "inference_parity"),
        ("preprocessing", "preprocessing_diagnostic"),
        ("product_output", "product_output"),
    ):
        report = reports[kind]
        stage = "product-output" if name == "product_output" else "tensor-quality"
        owner = source.resolve(controls[stage]["path"]).parent if stage in controls else directory
        for key, entry in zip(
            IMPLEMENTATIONS, (report["reference"], *report["comparisons"]), strict=True
        ):
            base = (directory if key == "tas" else owner) / stage
            if name == "product_output":
                run = tuning_run(
                    identity, key, profiles.get(key, {"cuda_graph": False}), policy, 10
                )
                path = base / key / "run-01/manifest.json"
                if not path.exists():
                    write_json(path, run)
                entry.update(
                    run_manifest=source.canonical(path),
                    run_manifest_sha256=artifact(source, path)["sha256"],
                    output_sha256=run["measured"]["output"]["sha256"],
                )
                continue
            inference = name == "inference" and key != "trtvideo"
            scope = "shared-input-inference" if inference else "production-preprocessing"
            path = base / ("inference" if inference else "production") / key / "manifest.json"
            canonical = None
            if inference:
                canonical = report["reference"]["capture_manifest_sha256"]
                report["assets"]["canonical_input_manifest_sha256"] = canonical
                entry["canonical_input_manifest_sha256"] = canonical
            if not path.exists():
                rows = tensors(name == "preprocessing" and key != "trtvideo", identity["variant"])
                write_capture_manifest(
                    path,
                    capture_scope="production-reference" if key == "trtvideo" else scope,
                    implementation=IMPLEMENTATIONS[key],
                    execution_profile=entry["execution_profile"],
                    image=entry["image"],
                    input_sha256="i" * 64,
                    onnx_sha256="o" * 64,
                    engine_sha256="e" * 64,
                    canonical_input_manifest_sha256=canonical,
                    workload_id=identity["workload_id"],
                    variant=identity["variant"],
                    artifacts=[
                        TensorArtifact(
                            stage=row["stage"],
                            frame_index=row["frame_index"],
                            shape=tuple(row["shape"]),
                            path=f"{row['stage']}-{row['frame_index']}.f32",
                            sha256="d" * 64,
                            size_bytes=row["metrics"]["elements"] * 4,
                        )
                        for row in rows
                    ],
                )
            entry["capture_manifest_sha256"] = artifact(source, path)["sha256"]
        path = directory / stage / (report["document_type"] + ".json")
        evidence[name] = artifact(source, write_json(path, report))
    return evidence


@cache
def _session_files() -> tuple[tuple[Path, bytes], ...]:
    """Build the four-workload archive once and give each mutation independent files."""
    with TemporaryDirectory() as root:
        source = _build_session(Path(root))
        return tuple(
            (path.relative_to(source.root), path.read_bytes())
            for path in source.root.rglob("*")
            if path.is_file()
        )


def winner_product_files(source, directory, report, identity, profiles, policy):
    """Keep the linked files, but no MP4s, in the portable publication fixture."""
    report["visual_crops"] = {}
    for key, entry in zip(
        IMPLEMENTATIONS, (report["reference"], *report["comparisons"]), strict=True
    ):
        base = directory / key
        run = tuning_run(identity, key, profiles.get(key, {"cuda_graph": False}), policy, 10)
        path = write_json(base / "run-01/manifest.json", run)
        entry.update(
            run_manifest=source.canonical(path),
            run_manifest_sha256=artifact(source, path)["sha256"],
            output_sha256=run["measured"]["output"]["sha256"],
        )
        crop = base / "crop.png"
        crop.write_bytes(b"crop")
        report["visual_crops"][entry["implementation"]] = [artifact(source, crop)]
        if key == "trtvideo":
            continue
        log = base / "ffmpeg.log"
        log.write_bytes(b"metrics")
        for name, metric in entry["metrics"].items():
            stats = base / f"{name}.stats"
            stats.write_bytes(name.encode())
            metric.update(
                stats_path=source.canonical(stats),
                stats_sha256=artifact(source, stats)["sha256"],
                ffmpeg_log=source.canonical(log),
                ffmpeg_log_sha256=artifact(source, log)["sha256"],
            )
    return write_json(directory / "product-output-parity.json", report)


@pytest.fixture
def tas_evidence(tmp_path: Path) -> EvidenceSource:
    source = EvidenceSource(tmp_path / "artefacts/benchmarks/comparative/tuning")
    for relative, data in _session_files():
        path = source.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return source


def _build_session(tmp_path: Path) -> EvidenceSource:
    """Synthetic full publication without GPU imports or real TAS measurements."""
    source = EvidenceSource(tmp_path / "artefacts/benchmarks/comparative/tuning")
    implementations = json.loads(Path("benchmarks/implementations.json").read_text())[
        "implementations"
    ]
    revision = "a" * 40
    hardware = {
        "cpu": {"model": "Synthetic CPU", "logical_cores": 12},
        "gpu": {
            "index": 2,
            "name": "Synthetic GPU",
            "driver_version": "test-driver",
            "power_limit_w": 350,
        },
    }
    profile = PROFILES["tas-nvdec-nelux"]
    matrices: dict[str, Any] = {}
    for base, _, variant in CANONICAL_WORKLOADS:
        directory = source.root / f"{base}-{variant}"
        workload_path = Path(f"benchmarks/workloads/{base}.json")
        workload = json.loads(workload_path.read_text())
        workload_id = workload["id"]
        contract_path = Path("benchmarks/tuning") / (
            "span_candidates.json" if base.startswith("liveaction") else "candidates.json"
        )
        contract = json.loads(contract_path.read_text())
        quality_root = directory / "winner-quality/tas-nvdec-nelux__vstrt-s1-g0"
        captures = {}
        for name in ("vstrt", "tas"):
            capture_path = write_json(
                quality_root / f"tensor-quality/inference/{name}/manifest.json",
                {
                    "implementation": IMPLEMENTATIONS[name],
                    "artifacts": [{"stage": "output", "frame_index": 0, "sha256": name * 16}],
                },
            )
            captures[name] = artifact(source, capture_path)["sha256"]
        winner_profiles = {"vstrt": VSTRT_PROFILE, "tas": profile}
        reports = winner_reports(workload, variant, winner_profiles, revision, captures)
        tensor_paths = {
            report["document_type"]: write_json(
                quality_root / f"tensor-quality/{report['document_type']}.json", report
            )
            for name, report in reports.items()
            if name != "product_output"
        }
        tuning = TuningContract.from_dict(contract)
        identity = {
            "workload_id": workload_id,
            "variant": variant,
            "gpu_id": 2,
            "repository_revision": revision,
            "environment": hardware,
            "tas_revision": implementations["tas"]["source_revision"],
            "adapter_sha256": "c" * 64,
            "images": {key: {"id": key} for key in IMPLEMENTATIONS},
            "files": {
                "workload_manifest": {
                    "sha256": hashlib.sha256(workload_path.read_bytes()).hexdigest()
                },
                "input": {"sha256": "i" * 64},
                "onnx": {"sha256": "o" * 64},
                "engine": {"sha256": "e" * 64},
                "engine_manifest": {"sha256": "m" * 64},
                "tas_engine": {"sha256": "e" * 64},
                "tas_engine_manifest": {"sha256": "m" * 64},
            },
        }
        product_path = winner_product_files(
            source,
            quality_root / "product-output",
            reports["product_output"],
            identity,
            winner_profiles,
            tuning.search.confirmation,
        )
        profiles = {}
        tas_identities = {}
        version = 2 if variant == "720p" else 1
        controls = {}
        for candidate_id, tas_profile in PROFILES.items():
            parent = directory / "tas-preflight" / candidate_id
            evidence = preflight_reports(
                source,
                parent,
                workload,
                identity,
                tas_profile,
                controls,
                tuning.search.confirmation,
            )
            result = {
                "schema_version": version,
                **({"control_sources": controls} if version == 2 else {}),
                "identity": identity,
                "candidate_id": candidate_id,
                "execution_profile": tas_profile,
                "status": "valid",
                "returncode": 0,
                "errors": [],
                "evidence": evidence,
            }
            result_record = artifact(source, write_json(parent / "result.json", result))
            profiles[candidate_id] = {**result, "result": result_record}
            run_path = parent / "product-output/tas/run-01/manifest.json"
            tas_identities[candidate_id] = extract_run_identity(json.loads(run_path.read_text()))
            if version == 2 and not controls:
                controls = dict.fromkeys(("tensor-quality", "product-output"), result_record)
        preflight_path = write_json(
            directory / "tas-preflight/preflight.json",
            {
                "schema_version": version,
                "document_type": "tas-quality-preflight",
                "identity": identity,
                "status": "valid",
                "eligible_candidates": list(profiles),
                "profiles": profiles,
            },
        )
        state = {
            "schema_version": 3,
            "document_type": "adaptive-tuning-search",
            "status": "complete",
            "tas_preflight": artifact(source, preflight_path),
            "workload_sha256": hashlib.sha256(workload_path.read_bytes()).hexdigest(),
            "benchmark_contract_version": 2,
            "workload_id": workload_id,
            "variant": variant,
            "contract": {
                "path": contract_path.as_posix(),
                "sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
                "schema_version": contract["schema_version"],
            },
            "search_policy": contract["search"],
            "selection_policy": contract["selection"],
            "implementations": search_implementations(source, directory, identity, tuning),
        }
        state_path = write_json(directory / "search-state.json", state)
        selection = replay_tuned_search(
            contract=tuning,
            workload=workload,
            variant=variant,
            sweep_dir=directory,
            source=source,
            search_state=state,
            state_sha=artifact(source, state_path)["sha256"],
            tas_identities=tas_identities,
        ).selection
        assert selection["status"] == "valid", selection["errors"]
        selection_path = write_json(directory / "selection.json", selection)
        quality = {
            "inference_parity": artifact(source, tensor_paths["inference-parity"]),
            "preprocessing_diagnostic": artifact(source, tensor_paths["preprocessing-diagnostic"]),
            "product_output": artifact(source, product_path),
        }
        directory = directory / "winner-campaign/test"
        runs = {}
        for name, fps in (("trtvideo", 11), ("vstrt", 9), ("tas", 10)):
            # Same engine bytes are legitimate; image/run/capture provenance remains separate.
            environment = {
                "image": {"repository_revision": revision, "id": name, "source_dirty": "0"},
                "software": {"python": "3.12"},
                "implementation": implementations.get(name, {}),
                **hardware,
            }
            params = {
                **selection["winners"].get(name, {}).get("execution_profile", {}),
                "frames": 1000,
                "warmup_frames": workload["benchmark"]["warmup_frames"],
                "gpu_id": 0,
                "bitrate_validation": True,
                "nvml_sample_interval_ms": 100,
                "encoder": {"target_bitrate_bps": 35_000_000 if variant == "720p" else 60_000_000},
            }
            run: dict[str, Any] = {
                **performance_run(params, fps, variant),
                "workload_id": workload_id,
                "variant": variant,
                "product": IMPLEMENTATIONS[name],
                "run_index": 1,
                "benchmark_contract_version": 2,
                "started_at_utc": "2026-09-06T00:00:00Z",
                "environment": environment,
                "assets": {
                    "input": {"sha256": "i" * 64},
                    "onnx": {"sha256": "o" * 64},
                    "engine": {"sha256": "e" * 64},
                    "workload_manifest": {
                        "sha256": hashlib.sha256(workload_path.read_bytes()).hexdigest()
                    },
                    "engine_manifest": {"sha256": "m" * 64},
                },
            }
            if name == "trtvideo":
                run["measured"]["metrics"]["lifecycle"]["sdr_conversion"] = SDR_CONVERSION
            if name == "tas":
                _tas_runtime(run, identity)
            runs[name] = run
        _, summary, _ = summarize_rounds(
            [runs] * 3, workload=workload, idle_seconds=10, execution_profile="tuned"
        )
        campaign = {
            **summary,
            "publishable": True,
            "execution_profile": "tuned",
            "rounds": [],
            "quality": {
                k: {"report": v["path"], "sha256": v["sha256"]} for k, v in quality.items()
            },
        }
        config = CampaignConfig.create(
            execution_profile="tuned",
            implementation_arguments={
                key: value["runner_arguments"] for key, value in selection["winners"].items()
            },
        )
        write_campaign_config(directory / CONFIG_NAME, config)
        write_campaign_events(directory, 3)
        campaign["execution"] = {"runner_arguments": config.implementation_arguments}
        for key, filename in (("config", CONFIG_NAME), ("event_log", EVENT_LOG_NAME)):
            record = artifact(source, directory / filename)
            campaign["execution"][key] = record["path"]
            campaign["execution"][f"{key}_sha256"] = record["sha256"]
        for index in range(1, 4):
            files = {
                name: artifact(
                    source,
                    write_json(directory / f"{name}/round-{index:02d}/run-01/manifest.json", run),
                )
                for name, run in runs.items()
            }
            campaign["rounds"].append(
                {
                    "index": index,
                    "order": list(ROUND_ORDERS[index]),
                    "manifests": {k: v["path"] for k, v in files.items()},
                    "manifest_sha256": {k: v["sha256"] for k, v in files.items()},
                }
            )
        campaign_path = write_json(directory / "campaign.json", campaign)
        matrix = matrices.setdefault(
            base,
            {
                "status": "valid",
                "publishable": True,
                "environment": {"repository_revision": revision, "gpu": hardware["gpu"]},
                "variants": {},
            },
        )
        matrix["variants"][variant] = {
            "campaign": artifact(source, campaign_path),
            "quality": quality,
            "selection": artifact(source, selection_path),
            "search_state": artifact(source, state_path),
            "winners": selection["winners"],
        }
    for base, matrix in matrices.items():
        write_json(source.root / f"{base}-matrix.json", matrix)
    return source


def publish(source: EvidenceSource) -> dict[str, Any]:
    return build_document(source, Path("benchmarks/implementations.json"))


def test_optional_diagnostics_ignore_booleans_and_nonfinite_values():
    values = [True, False, None, float("nan"), float("inf"), 0.3, 0.6]
    assert _optional_min(values) == 0.3
    assert _optional_max(values) == 0.6


def replace_quality(source, kind, edit):
    """Re-seal the complete report chain so only the contents can fail."""
    matrix_path = source.root / "realesrgan_x2plus_madrid-matrix.json"
    matrix = json.loads(matrix_path.read_bytes())
    entry = matrix["variants"]["720p"]
    path = source.resolve(entry["quality"][kind]["path"])
    report = json.loads(path.read_bytes())
    edit(report)
    record = artifact(source, write_json(path.with_name("final.json"), report))
    entry["quality"][kind] = record
    campaign_path = source.resolve(entry["campaign"]["path"])
    campaign = json.loads(campaign_path.read_bytes())
    campaign["quality"][kind].update(report=record["path"], sha256=record["sha256"])
    entry["campaign"] = artifact(source, write_json(campaign_path, campaign))
    write_json(matrix_path, matrix)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("psnr.average_db", 1, "PSNR must"),
        ("ssim.all", 0.1, "SSIM must"),
        ("psnr.frames", 1, "frame count"),
        ("ssim.frames", True, "frame count"),
        ("psnr.average_db", None, "exact-match"),
    ],
)
def test_resealed_product_quality_must_pass_workload_thresholds(tas_evidence, field, value, error):
    def edit(report):
        metric, key = field.split(".")
        report["comparisons"][0]["metrics"][metric][key] = value

    replace_quality(tas_evidence, "product_output", edit)
    with pytest.raises(PublicationError, match=error):
        publish(tas_evidence)


@pytest.mark.parametrize(
    "filename",
    ["trtvideo/run-01/manifest.json", "tas/ssim.stats", "vstrt/ffmpeg.log", "tas/crop.png"],
)
def test_export_requires_linked_product_output_files(tas_evidence, filename):
    path = next(tas_evidence.root.glob(f"*/winner-quality/*/product-output/{filename}"))
    path.unlink()
    with pytest.raises(PublicationError, match="winner product-output artifacts"):
        publish(tas_evidence)


def test_exact_product_match_has_null_psnr(tas_evidence):
    def edit(report):
        metrics = report["comparisons"][0]["metrics"]
        metrics["psnr"].update(exact=True, average_db=None)
        metrics["ssim"]["all"] = 1

    replace_quality(tas_evidence, "product_output", edit)
    assert publish(tas_evidence)["publishable"]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("tensor", "rmse must"),
        ("thresholds", "thresholds changed"),
        ("duplicate", "comparison set changed"),
        ("frames", "frame indices"),
    ],
)
def test_resealed_inference_must_match_canonical_quality(tas_evidence, change, error):
    def edit(report):
        if change == "tensor":
            report["comparisons"][0]["tensors"][1]["metrics"].update(
                exact=False, rmse=1, psnr_db=60
            )
        elif change == "thresholds":
            report["thresholds"]["output"]["rmse"] = 1
        elif change == "duplicate":
            report["comparisons"][1] = report["comparisons"][0]
        else:
            report["frame_indices"] = [0]

    replace_quality(tas_evidence, "inference_parity", edit)
    with pytest.raises(PublicationError, match=error):
        publish(tas_evidence)


def test_active_publication_retains_native_tas_metadata_and_selection(
    tas_evidence: EvidenceSource,
) -> None:
    document = publish(tas_evidence)
    assert document["schema_version"] == 7
    for workload_id, frames in (
        ("liveaction-span-madrid-v1", 1000),
        ("realesrgan-x2plus-madrid-v1", 300),
    ):
        record = document["methodology"]["adaptive_search_by_workload"][workload_id]
        assert record["contract"]["search"]["reconnaissance"]["measured_frames"] == frames
        assert record["sha256"] == hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()
    assert document["scope"]["participants"] == ["trtvideo", "vstrt", "tas"]
    assert document["environment"]["implementations"]["tas"]["product"] == "TheAnimeScripter"
    workload = document["workloads"][0]
    tas = workload["final_campaign"]["results"][2]
    metadata = document["environment"]["implementations"]["tas"]
    for name in ("python", "torch", "tensorrt", "nelux"):
        assert tas["runtime"]["software"][name] == metadata[f"{name}_version"]
    assert tas["runtime"]["native_execution"]["adapter_sha256"] == "c" * 64
    assert tas["execution_profile"]["writer"] == "nelux"
    assert tas["run_evidence"][0]["sha256"]
    assert tas["engine_manifest_sha256"] == "m" * 64
    candidates = workload["selection"]["candidates"]
    assert next(c for c in candidates if c["implementation"] == "tas")["median_cpu_cores"] == 1.5
    assert workload["selection"]["search"]["completion"]["tas"] == "grid-exhausted"
    assert workload["selection"]["tas_preflight"]["candidates"][0]["status"] == "valid"
    assert workload["selection"]["tas_preflight"]["status"] == "valid"
    assert len(workload["selection"]["tas_preflight"]["eligible_candidates"]) == 4
    assert workload["selection"]["tas_preflight"]["candidates"][0]["quality"]["inference_parity"]
    assert (
        document["external_output_identity"]["independent_provenance"]["engine_sha256_differ"]
        is False
    )
    assert document["external_output_identity"]["all_candidate_tensor_sets_identical"] is False


@pytest.mark.parametrize("field", ["path", "sha256", "search_policy"])
def test_publication_rejects_misattributed_span_contract(tas_evidence, field):
    path = tas_evidence.root / "liveaction_span_madrid-1080p/search-state.json"
    state = json.loads(path.read_text())
    if field == "search_policy":
        state[field]["reconnaissance"]["measured_frames"] = 300
    else:
        other = json.loads(
            (tas_evidence.root / "realesrgan_x2plus_madrid-1080p/search-state.json").read_text()
        )
        state["contract"][field] = other["contract"][field]
    write_json(path, state)
    reseal_selection(tas_evidence, path.parent)
    with pytest.raises(PublicationError, match="Workload tuning contract"):
        publish(tas_evidence)


def test_matching_suite_and_run_counts_cannot_override_span_policy(tas_evidence):
    directory = (
        tas_evidence.root
        / "liveaction_span_madrid-720p/candidates/tas/tas-nvdec-nelux/reconnaissance/performance"
    )
    for path in (directory / "suite.json", directory / "run-01/manifest.json"):
        value = json.loads(path.read_text())
        value["parameters"]["frames"] = 300
        write_json(path, value)
    reseal_selection(tas_evidence, directory.parents[4])
    with pytest.raises(PublicationError, match="changed stage parameters"):
        publish(tas_evidence)


def test_publication_consumes_matrix_producer_evidence_contract(
    tas_evidence: EvidenceSource, tmp_path: Path
) -> None:
    for base in dict.fromkeys(item[0] for item in CANONICAL_WORKLOADS):
        matrix_path = tas_evidence.root / f"{base}-matrix.json"
        matrix = json.loads(matrix_path.read_text())
        wrappers = {}
        for variant, entry in matrix["variants"].items():
            directory = tas_evidence.root / f"{base}-{variant}"
            selection = json.loads((directory / "selection.json").read_text())
            wrappers[variant] = write_json(
                directory / "final-campaign.json",
                {
                    "schema_version": 3,
                    "document_type": "tuned-winner-campaign",
                    "status": "valid",
                    "workload_id": selection["workload_id"],
                    "variant": variant,
                    "winners": selection["winners"],
                    "selection": entry["selection"],
                    "campaign": entry["campaign"],
                    "quality": entry["quality"],
                },
            )
        write_json(
            matrix_path,
            verify_matrix(
                root=tmp_path,
                campaign_reports=wrappers,
                workload=json.loads(Path(f"benchmarks/workloads/{base}.json").read_text()),
            ),
        )

    document = publish(tas_evidence)

    assert document["status"] == "valid"
    assert document["publishable"] is True
    for item in document["publication_matrices"]:
        assert item["evidence"]["document_type"] == "tuned-publication-matrix"
    for (base, _, _), workload in zip(CANONICAL_WORKLOADS, document["workloads"], strict=True):
        matrix = json.loads((tas_evidence.root / f"{base}-matrix.json").read_text())
        entry = matrix["variants"][workload["variant"]]
        final = workload["final_campaign"]
        assert final["campaign"] == entry["campaign"]
        for kind, record in entry["quality"].items():
            assert final["quality"][kind]["sha256"] == record["sha256"]
            assert final["quality"][kind]["path"] == record["path"]


def test_active_publication_rejects_legacy_participants(tas_evidence: EvidenceSource) -> None:
    path = next(tas_evidence.root.glob("*/winner-campaign/test/campaign.json"))
    campaign = json.loads(path.read_text())
    campaign["implementations"]["vsgan"] = campaign["implementations"].pop("tas")
    write_json(path, campaign)
    refresh_campaign_hash(tas_evidence, path)
    with pytest.raises(PublicationError, match="trtvideo, vstrt, and tas"):
        publish(tas_evidence)


@pytest.mark.parametrize("stage", ["preflight", "confirmation", "campaign"])
@pytest.mark.parametrize(
    ("key", "value"), [("writer", "ffmpeg"), ("decode_method", "cpu"), ("processed_frames", 1)]
)
def test_publication_rejects_tas_native_drift_after_rehash(tas_evidence, stage, key, value):
    directory = tas_evidence.root / "realesrgan_x2plus_madrid-720p"

    def change(path):
        run = json.loads(path.read_text())
        run["measured"]["validation"]["runtime_evidence"][key] = value
        return artifact(tas_evidence, write_json(path, run))["sha256"]

    if stage == "preflight":

        def edit(report, profile):
            entry = report["comparisons"][1]
            entry["run_manifest_sha256"] = change(tas_evidence.resolve(entry["run_manifest"]))

        edit_profile(tas_evidence, "720p", "tas-nvdec-nelux", "product_output", edit)
    elif stage == "confirmation":
        change(
            directory
            / "candidates/tas/tas-nvdec-nelux/confirmation/performance/run-01/manifest.json"
        )
        reseal_selection(tas_evidence, directory)
    else:
        paths = list(directory.glob("winner-campaign/test/tas/round-*/run-01/manifest.json"))
        for path in paths:
            change(path)
        reseal_campaign(tas_evidence, paths[0])
    with pytest.raises(PublicationError, match="native execution differs"):
        publish(tas_evidence)


def reseal_preflight(source, path):
    directory = path.parent.parent
    for filename in ("search-state.json", "selection.json"):
        record = directory / filename
        data = json.loads(record.read_text())
        data["tas_preflight"] = artifact(source, path)
        write_json(record, data)
    reseal_selection(source, directory)


def test_tas_preflight_must_match_search_state(tas_evidence):
    path = next(tas_evidence.root.glob("*/search-state.json"))
    state = json.loads(path.read_text())
    state["tas_preflight"]["sha256"] = "0" * 64
    write_json(path, state)
    reseal_selection(tas_evidence, path.parent)
    with pytest.raises(PublicationError, match="different TAS preflight"):
        publish(tas_evidence)


@pytest.mark.parametrize(
    "key,value",
    [
        ("repository_revision", "other"),
        ("workload_id", "different"),
        ("variant", "360p"),
        ("environment.gpu.power_limit_w", 400),
        ("environment.gpu.driver_version", "different"),
        ("images.vstrt.id", "different"),
        ("gpu_id", 1),
        ("tas_revision", "different"),
        ("adapter_sha256", "different"),
        ("files.engine.sha256", "different"),
        ("files.tas_engine_manifest.sha256", "different"),
        ("files.onnx.sha256", "different"),
        ("files.workload_manifest.sha256", "different"),
    ],
)
def test_preflight_identity_must_match_campaign_after_rehash(tas_evidence, key, value):
    path = next(tas_evidence.root.glob("*-1080p/tas-preflight/preflight.json"))
    report = json.loads(path.read_text())
    record = report["identity"]
    *parents, field = key.split(".")
    for parent in parents:
        record = record[parent]
    record[field] = value
    for profile in report["profiles"].values():
        profile["identity"] = report["identity"]
        result_path = tas_evidence.resolve(profile["result"]["path"])
        write_json(result_path, {k: v for k, v in profile.items() if k != "result"})
        profile["result"] = artifact(tas_evidence, result_path)
    reseal_preflight(tas_evidence, write_json(path, report))
    with pytest.raises(PublicationError, match="TAS preflight .*differs"):
        publish(tas_evidence)


def test_publication_rejects_changed_tas_preflight(tas_evidence: EvidenceSource) -> None:
    path = next(tas_evidence.root.glob("*/tas-preflight/preflight.json"))
    preflight = json.loads(path.read_text())
    preflight["profiles"]["tas-cpu-ffmpeg"]["status"] = "disqualified"
    write_json(path, preflight)
    with pytest.raises(PublicationError, match="TAS preflight SHA256 changed"):
        publish(tas_evidence)


@pytest.mark.parametrize("redirect", [False, True])
def test_shared_preflight_requires_original_control_receipts(tas_evidence, redirect):
    path = next(tas_evidence.root.glob("*-720p/tas-preflight/preflight.json"))
    report = json.loads(path.read_text())
    report["schema_version"] = 2
    sources = {}
    for candidate_id, profile in report["profiles"].items():
        profile.update(schema_version=2, control_sources=sources.copy())
        if redirect and candidate_id == "tas-nvdec-nelux":
            profile["control_sources"]["product-output"] = report["profiles"]["tas-cpu-nelux"][
                "result"
            ]
        result_path = tas_evidence.resolve(profile["result"]["path"])
        write_json(result_path, {key: value for key, value in profile.items() if key != "result"})
        profile["result"] = artifact(tas_evidence, result_path)
        if not sources:
            sources = dict.fromkeys(("tensor-quality", "product-output"), profile["result"])
    write_json(path, report)
    reseal_preflight(tas_evidence, path)
    if redirect:
        with pytest.raises(PublicationError, match="control source changed"):
            publish(tas_evidence)
    else:
        assert publish(tas_evidence)["status"] == "valid"


def edit_profile(source, variant, candidate_id, name, edit):
    directory = source.root / f"realesrgan_x2plus_madrid-{variant}"
    path = directory / "tas-preflight/preflight.json"
    report = json.loads(path.read_text())
    profile = report["profiles"][candidate_id]
    evidence = profile["evidence"]
    quality_path = source.resolve(evidence[name]["path"])
    quality = json.loads(quality_path.read_text())
    edit(quality, profile)
    evidence[name] = artifact(source, write_json(quality_path, quality))
    result_path = source.resolve(profile["result"]["path"])
    result = {key: value for key, value in profile.items() if key != "result"}
    profile["result"] = artifact(source, write_json(result_path, result))
    report["eligible_candidates"] = [
        key for key, row in report["profiles"].items() if row["status"] == "valid"
    ]
    reseal_preflight(source, write_json(path, report))


@pytest.mark.parametrize(
    "variant,candidate,name,change,error",
    [
        ("720p", "tas-nvdec-nelux", "product_output", "psnr", "PSNR must"),
        ("1080p", "tas-nvdec-nelux", "product_output", "psnr", "PSNR must"),
        ("720p", "tas-cpu-nelux", "product_output", "ssim", "SSIM must"),
        ("720p", "tas-cpu-nelux", "product_output", "frames", "frame count"),
        ("720p", "tas-cpu-nelux", "product_output", "frame_count", "frame count"),
        ("1080p", "tas-cpu-nelux", "product_output", "packet_count", "packet count"),
        ("720p", "tas-cpu-nelux", "product_output", "threshold", "thresholds"),
        ("720p", "tas-cpu-nelux", "product_output", "owner", "references another run"),
        ("1080p", "tas-cpu-nelux", "product_output", "profile", "execution profile"),
        ("720p", "tas-cpu-nelux", "inference", "owner", "capture SHA256"),
        ("720p", "tas-cpu-nelux", "inference", "input", "canonical input tensor differs"),
        ("1080p", "tas-cpu-nelux", "inference", "capture", "capture frame indices"),
        ("720p", "tas-cpu-nelux", "inference", "profile", "execution profile"),
        ("1080p", "tas-cpu-nelux", "inference", "volume", "volume"),
        ("720p", "tas-cpu-nelux", "inference", "rmse", "rmse must"),
        ("720p", "tas-cpu-nelux", "inference", "control", "rmse must"),
        ("720p", "tas-cpu-nelux", "inference", "missing", "Incomplete tensor evidence"),
    ],
)
def test_preflight_rechecks_every_eligible_profile(
    tas_evidence, variant, candidate, name, change, error
):
    def edit(report, profile):
        control, tas = report["comparisons"]
        if change == "psnr":
            tas["metrics"]["psnr"]["average_db"] = 1
        elif change == "ssim":
            control["metrics"]["ssim"]["all"] = 0.1
        elif change == "frames":
            tas["metrics"]["ssim"]["frames"] = 1
        elif change in ("frame_count", "packet_count"):
            path = tas_evidence.resolve(tas["run_manifest"])
            run = json.loads(path.read_text())
            run["measured"]["validation"]["observed"][change] = 1
            tas["run_manifest_sha256"] = artifact(tas_evidence, write_json(path, run))["sha256"]
        elif change == "threshold":
            report["thresholds"]["psnr_min_db"] = 1
        elif change == "owner" and name == "product_output":
            reference = report["reference"]
            original = tas_evidence.resolve(reference["run_manifest"])
            other = tas_evidence.resolve(profile["result"]["path"]).parent
            copy = other / "product-output/trtvideo/run-01/manifest.json"
            write_json(copy, json.loads(original.read_text()))
            reference["run_manifest"] = tas_evidence.canonical(copy)
        elif change == "owner":
            control["capture_manifest_sha256"] = "0" * 64
        elif change in ("input", "capture"):
            directory = tas_evidence.resolve(profile["result"]["path"]).parent
            path = directory / "tensor-quality/inference/tas/manifest.json"
            capture = json.loads(path.read_text())
            if change == "input":
                capture["artifacts"][0]["sha256"] = "0" * 64
            else:
                del capture["artifacts"][-2:]
            tas["capture_manifest_sha256"] = artifact(tas_evidence, write_json(path, capture))[
                "sha256"
            ]
        elif change == "profile" and name == "product_output":
            path = tas_evidence.resolve(tas["run_manifest"])
            run = json.loads(path.read_text())
            run["parameters"]["decode_method"] = "nvdec"
            tas["run_manifest_sha256"] = artifact(tas_evidence, write_json(path, run))["sha256"]
        elif change == "profile":
            tas["execution_profile"]["decode_method"] = "nvdec"
        elif change == "volume":
            tas["tensors"][1]["metrics"]["elements"] -= 1
        elif change == "missing":
            tas["tensors"].pop()
        else:
            row = control if change == "control" else tas
            row["tensors"][1]["metrics"].update(exact=False, rmse=1, psnr_db=60)

    edit_profile(tas_evidence, variant, candidate, name, edit)
    with pytest.raises(PublicationError, match=error):
        publish(tas_evidence)


def test_exact_preflight_and_diagnostic_preprocessing_remain_publishable(tas_evidence):
    def exact(report, _):
        metrics = report["comparisons"][1]["metrics"]
        metrics["psnr"].update(exact=True, average_db=None)
        metrics["ssim"]["all"] = 1

    def diagnostic(report, _):
        report["comparisons"][1]["tensors"][0]["metrics"]["rmse"] = 1

    edit_profile(tas_evidence, "720p", "tas-nvdec-nelux", "product_output", exact)
    edit_profile(tas_evidence, "720p", "tas-nvdec-nelux", "preprocessing", diagnostic)
    assert publish(tas_evidence)["publishable"]


def fail_first_output(row):
    tensor = next(t for t in row["tensors"] if t["stage"] == "output")
    message = "rmse must be <= 0.007843, got 0.01"
    tensor["metrics"].update(exact=False, sha256_equal=False, p99_abs=0.01, rmse=0.01, psnr_db=44.0)
    tensor.update(status="invalid", errors=[message])
    return f"output frame 0: {message}"


@pytest.mark.parametrize("variant", ["720p", "1080p"])
@pytest.mark.parametrize("failure", ["inference", "product", "redirected"])
def test_preflight_requires_evidence_from_the_excluded_profile(tas_evidence, variant, failure):
    def disqualify(report, profile):
        row = report["comparisons"][1]
        if failure == "inference":
            errors = [fail_first_output(row)]
            capture = (
                tas_evidence.resolve(profile["result"]["path"]).parent
                / "tensor-quality/inference/tas/manifest.json"
            )
            value = json.loads(capture.read_text())
            first = next(
                item
                for item in value["artifacts"]
                if item["stage"] == "output" and item["frame_index"] == 0
            )
            first["sha256"] = "b" * 64
            row["capture_manifest_sha256"] = artifact(tas_evidence, write_json(capture, value))[
                "sha256"
            ]
            del profile["evidence"]["product_output"]
        else:
            if failure == "redirected":
                other = (
                    directory
                    / "tas-preflight/tas-nvdec-nelux/product-output/product-output-parity.json"
                )
                foreign = json.loads(other.read_text())["comparisons"][1]
                for key in ("run_manifest", "run_manifest_sha256", "output_sha256"):
                    row[key] = foreign[key]
            row["metrics"]["psnr"]["average_db"] = 30
            errors = ProductOutputThresholds.from_dict(report["thresholds"]).evaluate(
                row["metrics"], frames=1000
            )
        row.update(status="invalid", errors=errors)
        report.update(
            status="invalid", publishable=False, errors=[f"TheAnimeScripter: {e}" for e in errors]
        )
        profile.update(status="disqualified", returncode=2, errors=errors)

    candidate = "tas-cpu-ffmpeg"
    directory = tas_evidence.root / f"realesrgan_x2plus_madrid-{variant}"
    edit_profile(
        tas_evidence,
        variant,
        candidate,
        "inference" if failure == "inference" else "product_output",
        disqualify,
    )
    path = directory / "tas-preflight/preflight.json"
    report = json.loads(path.read_text())
    if report["schema_version"] == 2:
        # A tensor rejection stops before product capture. Otherwise both controls exist.
        controls = {"tensor-quality": report["profiles"][candidate]["result"]}
        if failure != "inference":
            controls["product-output"] = report["profiles"][candidate]["result"]
        workload = json.loads(
            Path("benchmarks/workloads/realesrgan_x2plus_madrid.json").read_text()
        )
        contract = TuningContract.from_dict(
            json.loads(Path("benchmarks/tuning/candidates.json").read_text())
        )
        for key in report["eligible_candidates"]:
            profile = report["profiles"][key]
            profile["control_sources"] = controls.copy()
            result_path = tas_evidence.resolve(profile["result"]["path"])
            profile["evidence"] = preflight_reports(
                tas_evidence,
                result_path.parent,
                workload,
                report["identity"],
                profile["execution_profile"],
                controls,
                contract.search.confirmation,
            )
            result = {k: v for k, v in profile.items() if k != "result"}
            profile["result"] = artifact(tas_evidence, write_json(result_path, result))
            controls.setdefault("product-output", profile["result"])
        reseal_preflight(tas_evidence, write_json(path, report))
    state = json.loads((directory / "search-state.json").read_text())
    tas = state["implementations"]["tas"]
    tas["quality_exclusions"] = [candidate]
    assert tas["reconnaissance"].pop(0)["candidate_id"] == candidate
    write_json(directory / "search-state.json", state)
    selection = json.loads((directory / "selection.json").read_text())
    selection["reconnaissance"] = [
        row for row in selection["reconnaissance"] if row["candidate_id"] != candidate
    ]
    write_json(directory / "selection.json", selection)
    reseal_selection(tas_evidence, directory)
    if failure == "redirected":
        with pytest.raises(PublicationError, match="references another run"):
            publish(tas_evidence)
    else:
        assert publish(tas_evidence)["publishable"]


@pytest.mark.parametrize(
    "change,error",
    [
        ("not-reproducible", "not reproducible"),
        ("no-reconnaissance", "Candidate set changed for reconnaissance"),
        ("grid", "incomplete or duplicate grid"),
        ("stop", "did not exhaust"),
        ("shortlist", "changed its shortlist"),
        ("probe", "changed its CUDA Graph probe"),
        ("exclusions", "changed quality exclusions"),
        ("confirmation", "confirm exactly"),
        ("status", "status changed"),
        ("search", "differs from the replayed search"),
    ],
)
def test_resealed_search_must_reproduce_selection(tas_evidence, change, error):
    directory = tas_evidence.root / "realesrgan_x2plus_madrid-720p"
    state = json.loads((directory / "search-state.json").read_text())
    selection = json.loads((directory / "selection.json").read_text())
    tas = state["implementations"]["tas"]
    vstrt = state["implementations"]["vstrt"]
    if change == "not-reproducible":
        suite = json.loads(tas_evidence.resolve(tas["confirmation"][0]["suite"]).read_text())
        path = tas_evidence.resolve(suite["runs"][1]["manifest"])
        run = json.loads(path.read_text())
        run["reproducibility"]["publishable"] = False
        write_json(path, run)
    elif change == "no-reconnaissance":
        selection["reconnaissance"] = []
    elif change == "grid":
        tas["reconnaissance"].pop()
    elif change == "stop":
        vstrt["completion_reason"] = "range-exhausted"
    elif change == "shortlist":
        tas["shortlist"].reverse()
    elif change == "probe":
        vstrt["cuda_graph_probe"] = None
    elif change == "exclusions":
        tas["quality_exclusions"] = ["tas-cpu-ffmpeg"]
    elif change == "confirmation":
        tas["confirmation"].pop()
    elif change == "status":
        selection["candidates"][-1]["status"] = "disqualified"
    else:
        selection["search"]["completion"]["vstrt"] = "resource-ceiling"
    write_json(directory / "selection.json", selection)
    write_json(directory / "search-state.json", state)
    reseal_selection(tas_evidence, directory)
    with pytest.raises(PublicationError, match=error):
        publish(tas_evidence)


def replace_tas_confirmation(source, values, index=0):
    directory = source.root / "realesrgan_x2plus_madrid-720p"
    state = json.loads((directory / "search-state.json").read_text())
    selection = json.loads((directory / "selection.json").read_text())
    identity = json.loads((directory / "tas-preflight/preflight.json").read_text())["identity"]
    tuning = TuningContract.from_dict(json.loads(Path(state["contract"]["path"]).read_text()))
    row = state["implementations"]["tas"]["confirmation"][index]
    point = candidate_suite(
        source,
        directory,
        identity,
        tuning.candidate(row["candidate_id"]),
        "confirmation",
        tuning.search.confirmation,
        values,
    )
    row.update(point.as_dict())
    for candidate in [*selection["candidates"], selection["winners"]["tas"]]:
        if candidate["candidate_id"] == row["candidate_id"]:
            candidate.update(median_fps=point.median_fps, relative_spread=point.relative_spread)
    write_json(directory / "selection.json", selection)
    write_json(directory / "search-state.json", state)
    reseal_selection(source, directory)
    return directory


@pytest.mark.parametrize(
    "values,valid",
    [
        ([10], False),
        ([10, 10, 10, 10, 10], False),
        ([9.9, 10, 10.1], False),
        ([9.9, 10, 10.1, 10, 10], True),
        ([9.5, 10, 10, 10, 10], True),
    ],
)
def test_export_replays_initial_spread_and_run_count(tas_evidence, values, valid):
    replace_tas_confirmation(tas_evidence, values)
    if not valid:
        with pytest.raises(PublicationError, match="run count"):
            publish(tas_evidence)
        return
    selection = publish(tas_evidence)["workloads"][0]["selection"]
    tas = next(item for item in selection["candidates"] if item["implementation"] == "tas")
    assert tas["resource_measurement"]["run_count"] == 5


def test_export_rejects_wrong_winner_after_resealed_faster_confirmation(tas_evidence):
    replace_tas_confirmation(tas_evidence, [11] * 3, index=1)
    with pytest.raises(PublicationError, match="differs from the replayed search"):
        publish(tas_evidence)


def test_export_rechecks_disqualified_unstable_candidate(tas_evidence):
    directory = replace_tas_confirmation(tas_evidence, [10, 11, 12, 11, 11], index=1)
    path = directory / "selection.json"
    selection = json.loads(path.read_text())
    excluded = next(c for c in selection["candidates"] if c["candidate_id"] == "tas-nvdec-ffmpeg")
    excluded.update(
        status="disqualified",
        errors=["Performance spread exceeds the tuning selection contract (18.18% > 5.00%)"],
    )
    write_json(path, selection)
    reseal_selection(tas_evidence, directory)
    assert publish(tas_evidence)["publishable"]

    suite = json.loads(tas_evidence.resolve(excluded["evidence"]["suite"]).read_text())
    run_path = tas_evidence.resolve(suite["runs"][-1]["manifest"])
    run = json.loads(run_path.read_text())
    run["reproducibility"]["publishable"] = False
    write_json(run_path, run)
    reseal_selection(tas_evidence, directory)
    with pytest.raises(PublicationError, match="not reproducible"):
        publish(tas_evidence)


def promoted_selection(tas_evidence, *, defect="output"):
    directory = replace_tas_confirmation(tas_evidence, [11] * 3, index=1)
    path = directory / "selection.json"
    selection = json.loads(path.read_text())
    candidate_id = "tas-nvdec-ffmpeg"
    excluded = next(c for c in selection["candidates"] if c["candidate_id"] == candidate_id)
    failed = directory / f"winner-quality/{candidate_id}__vstrt-s1-g0/tensor-quality"
    workload = json.loads(Path("benchmarks/workloads/realesrgan_x2plus_madrid.json").read_text())
    identity = json.loads((directory / "tas-preflight/preflight.json").read_text())["identity"]
    tuning = TuningContract.from_dict(
        json.loads(Path("benchmarks/tuning/candidates.json").read_text())
    )
    preflight_reports(
        tas_evidence,
        failed.parent,
        workload,
        identity,
        excluded["execution_profile"],
        {},
        tuning.search.confirmation,
    )
    if defect == "shared" or defect.startswith("video-"):
        evidence = failed.parent / "product-output/product-output-parity.json"
        report = json.loads(evidence.read_text())
        reason = "PSNR must be >= 35 dB, got 30 dB"
        control, tas = report["comparisons"]
        report.update(status="invalid", publishable=False, errors=[])
        for row in report["comparisons"] if defect in {"shared", "video-both"} else [tas]:
            row["metrics"]["psnr"]["average_db"] = 30
            row.update(status="invalid", errors=[reason])
            report["errors"].append(f"{row['implementation']}: {reason}")
        if defect == "video-stale":
            tas["metrics"]["psnr"]["average_db"] = 45
        elif defect == "video-peer":
            control["metrics"]["ssim"]["all"] = 0.1
        elif defect == "video-frames":
            tas["metrics"]["ssim"]["frames"] -= 1
        elif defect == "video-threshold":
            report["thresholds"]["ssim_min"] = 0.1
        elif defect == "video-summary":
            report["errors"].clear()
        profiles = {"vstrt": VSTRT_PROFILE, "tas": excluded["execution_profile"]}
        winner_product_files(
            tas_evidence, evidence.parent, report, identity, profiles, tuning.search.confirmation
        )
        if defect in {"shared", "video-copy-peer", "video-reference", "video-identity"}:
            run = tas_evidence.resolve(tas["run_manifest"])
            data = json.loads(run.read_text())
            if defect == "video-identity":
                data["environment"]["image"]["id"] = "other"
            else:
                peer = report["reference"] if defect == "video-reference" else control
                tas["output_sha256"] = data["measured"]["output"]["sha256"] = peer["output_sha256"]
            tas["run_manifest_sha256"] = artifact(tas_evidence, write_json(run, data))["sha256"]
    else:
        evidence = failed / "inference-parity.json"
        report = json.loads(evidence.read_text())
        row = report["comparisons"][1]
        capture = failed / "inference/tas/manifest.json"
        value = json.loads(capture.read_text())
        for item in value["artifacts"]:
            if item["frame_index"] != 0:
                continue
            if item["stage"] == "output" and defect not in {"equal-output", "false-error"}:
                item["sha256"] = "b" * 64
            if item["stage"] == "input" and defect == "input":
                item["sha256"] = "b" * 64
        row["capture_manifest_sha256"] = artifact(tas_evidence, write_json(capture, value))[
            "sha256"
        ]
        tensor = next(t for t in row["tensors"] if t["stage"] == "output")
        reason = fail_first_output(row)
        row.update(status="invalid", errors=[reason])
        report.update(status="invalid", publishable=False, errors=[f"TheAnimeScripter: {reason}"])
        if defect == "passing":
            tensor["metrics"].update(rmse=0.001, psnr_db=60.0)
        elif defect in {"false-error", "false-match"}:
            tensor["metrics"]["sha256_equal"] = True
        elif defect == "missing":
            row["tensors"].pop()
        elif defect == "duplicate":
            row["tensors"][-1] = tensor
        elif defect == "threshold":
            report["thresholds"]["output"]["rmse"] = 0.1
        elif defect == "unrelated":
            report["errors"].append("capture failed")
    write_json(evidence, report)
    rejection = {"evidence": tas_evidence.canonical(evidence), "reason": reason}
    write_json(
        directory / "disqualifications.json",
        {"schema_version": 1, "entries": [{"candidate_id": candidate_id, **rejection}]},
    )
    selection["disqualifications"][candidate_id] = rejection
    excluded.update(status="disqualified", errors=[f"Full winner quality gate failed: {reason}"])
    write_json(path, selection)
    reseal_selection(tas_evidence, directory)
    return directory, evidence


@pytest.mark.parametrize(
    ("defect", "expected"),
    [
        ("input", "canonical input tensor differs"),
        ("equal-output", "output.*digest"),
        ("false-error", "output.*digest"),
        ("false-match", "output.*digest"),
        ("passing", "contradict metrics"),
        ("missing", "Incomplete tensor evidence"),
        ("duplicate", "duplicate tensor"),
        ("threshold", "thresholds changed"),
        ("unrelated", "contradicts tensor metrics"),
        ("shared", "same invalid MP4"),
        ("video-stale", "TheAnimeScripter"),
        ("video-peer", "vs-mlrt"),
        ("video-frames", "frame count"),
        ("video-threshold", "thresholds"),
        ("video-summary", "unaccounted errors"),
        ("video-identity", "implementation evidence"),
        ("video-reference", "identical to the reference"),
        ("video-copy-peer", "different verdicts"),
    ],
)
def test_export_cannot_promote_a_slower_winner_for_a_shared_defect(tas_evidence, defect, expected):
    promoted_selection(tas_evidence, defect=defect)
    with pytest.raises(PublicationError, match=expected):
        publish(tas_evidence)


@pytest.mark.parametrize(
    "defect", ["output", "input", "passing", "equal-output", "false-error", "false-match"]
)
def test_live_exclusion_needs_same_input_and_failed_output(tas_evidence, defect):
    directory, path = promoted_selection(tas_evidence, defect=defect)
    selection = json.loads((directory / "selection.json").read_text())
    context = InferenceEvidence(
        tas_evidence,
        json.loads(Path("benchmarks/workloads/realesrgan_x2plus_madrid.json").read_text()),
        "720p",
        selection["tas_preflight"],
        {c["candidate_id"]: c["execution_profile"] for c in selection["candidates"]},
    )
    if defect == "output":
        assert workflow._candidate_failures(path, tensor=True, evidence=context) == {
            "tas": selection["disqualifications"]["tas-nvdec-ffmpeg"]["reason"]
        }
    else:
        with pytest.raises(workflow.TuningWorkflowError, match="Shared-input inference"):
            workflow._candidate_failures(path, tensor=True, evidence=context)


@pytest.mark.parametrize(
    "defect",
    [
        "video-failure",
        "video-both",
        "shared",
        "video-stale",
        "video-peer",
        "video-frames",
        "video-identity",
        "video-copy-peer",
    ],
)
def test_product_exclusion_rechecks_both_scores_on_selection_and_resume(
    tas_evidence, defect, monkeypatch
):
    from benchmarks.scripts.workflow.operations import Job
    from benchmarks.scripts.workflow.receipts import _exclusion_receipt

    directory, path = promoted_selection(tas_evidence, defect=defect)
    selection = json.loads((directory / "selection.json").read_text())
    manifest = "benchmarks/workloads/realesrgan_x2plus_madrid.json"
    workload = json.loads(Path(manifest).read_text())
    root = tas_evidence.root.parents[3]
    write_json(root / manifest, workload)
    job = Job(manifest=manifest, variant="720p", engine="", tas_engine="")
    context = InferenceEvidence(
        tas_evidence,
        workload,
        job.variant,
        selection["tas_preflight"],
        {c["candidate_id"]: c["execution_profile"] for c in selection["candidates"]},
    )
    snapshots = iter([json.loads(path.read_text())])
    monkeypatch.setattr(workflow, "_load_json", lambda _: next(snapshots))
    if defect in {"video-failure", "video-both"}:
        reason = selection["disqualifications"]["tas-nvdec-ffmpeg"]["reason"]
        keys = ["tas", "vstrt"] if defect == "video-both" else ["tas"]
        assert workflow._candidate_failures(path, tensor=False, evidence=context) == dict.fromkeys(
            keys, reason
        )
        if defect == "video-both":
            return
        assert tas_evidence.canonical(path) in _exclusion_receipt(root, directory, selection, job)
        assert publish(tas_evidence)["publishable"]
    else:
        with pytest.raises(workflow.TuningWorkflowError):
            workflow._candidate_failures(path, tensor=False, evidence=context)
        with pytest.raises(ValueError, match="Invalid disqualification"):
            _exclusion_receipt(root, directory, selection, job)


def test_export_verifies_evidence_for_promoted_winner(tas_evidence):
    _, evidence = promoted_selection(tas_evidence)
    assert publish(tas_evidence)["publishable"]
    report = json.loads(evidence.read_text())
    report["comparisons"][1]["execution_profile"] = PROFILES["tas-cpu-ffmpeg"]
    write_json(evidence, report)
    with pytest.raises(PublicationError, match="TheAnimeScripter execution profile"):
        publish(tas_evidence)


def test_export_rechecks_graph_oom_in_moved_archive(tas_evidence, tmp_path):
    directory = tas_evidence.root / "realesrgan_x2plus_madrid-720p"
    state = json.loads((directory / "search-state.json").read_text())
    selection = json.loads((directory / "selection.json").read_text())
    vstrt = state["implementations"]["vstrt"]
    graph = vstrt["confirmation"].pop()
    suite_path = tas_evidence.resolve(graph["suite"])
    suite = json.loads(suite_path.read_text())
    run_path = tas_evidence.resolve(suite["runs"][0]["manifest"])
    stderr = run_path.with_name("warmup.stderr.log")
    stderr.write_text("CUDA_ERROR_OUT_OF_MEMORY")
    limit = {
        "kind": "cuda-out-of-memory",
        "candidate_id": graph["candidate_id"],
        "num_streams": graph["num_streams"],
        "suite": graph["suite"],
        "run_manifest": tas_evidence.canonical(run_path),
        "stderr": tas_evidence.canonical(stderr),
        "stderr_sha256": artifact(tas_evidence, stderr)["sha256"],
    }
    write_json(
        run_path,
        {
            "status": "invalid",
            "errors": ["Warmup process exited with code 1", "Warmup output was not created"],
            "warmup": {
                "returncode": 1,
                "validation": {"valid": False, "errors": ["Warmup output was not created"]},
                "metrics": {"wall_time_sec": 1, "nvml": telemetry()},
            },
            "artifacts": {"warmup_stderr": limit["stderr"]},
        },
    )
    suite["parameters"]["nvml_sample_interval_ms"] = 100
    suite.update(status="invalid", runs=[{"manifest": limit["run_manifest"]}])
    write_json(suite_path, suite)
    vstrt["cuda_graph_resource_limit"] = selection["search"]["cuda_graph_resource_limit"] = limit
    selection["candidates"] = [
        row for row in selection["candidates"] if row["candidate_id"] != graph["candidate_id"]
    ]
    write_json(directory / "selection.json", selection)
    write_json(directory / "search-state.json", state)
    reseal_selection(tas_evidence, directory)
    moved = EvidenceSource(tas_evidence.root.rename(tmp_path / "moved"))
    assert publish(moved)["publishable"]
    moved.resolve(limit["stderr"]).write_text("CUDA_ERROR_OUT_OF_MEMORY but log changed")
    with pytest.raises(PublicationError, match="resource-limit evidence"):
        publish(moved)


def test_candidate_resource_medians_come_from_the_matching_stage(
    tas_evidence: EvidenceSource,
) -> None:
    directory = tas_evidence.root / "realesrgan_x2plus_madrid-720p"
    paths = sorted(
        directory.glob("candidates/vstrt/vstrt-s1-g0/confirmation/performance/run-*/manifest.json")
    )
    for path, cores, vram in zip(paths, (1, 4, 7), (1000, 2000, 6000), strict=True):
        run = json.loads(path.read_text())
        metrics = run["measured"]["metrics"]
        metrics["cpu"] = cpu_usage(metrics["wall_time_sec"], cores=cores, count=12)
        run["measured"]["metrics"]["nvml"]["memory"].update(
            peak_delta_mib=vram,
            peak_used_mib=vram + 500,
        )
        write_json(path, run)
    reseal_selection(tas_evidence, directory)
    selection = publish(tas_evidence)["workloads"][0]["selection"]
    reconnaissance, confirmation = selection["reconnaissance"][0], selection["candidates"][0]
    assert reconnaissance["median_cpu_cores"] == 1.5
    assert reconnaissance["median_peak_vram_mib"] == 3000
    assert confirmation["median_cpu_cores"] == 4
    assert confirmation["median_peak_vram_mib"] == 2000  # Delta, not total memory or max of runs.
    for item, stage, frames, runs in (
        (reconnaissance, "reconnaissance", 300, 1),
        (confirmation, "confirmation", 1000, 3),
    ):
        measurement = item["resource_measurement"]
        assert measurement["stage"] == stage
        assert measurement["frames_per_run"] == frames
        assert measurement["run_count"] == runs == len(measurement["runs"])
        assert measurement["vram_metric"] == "peak_delta_mib"
        for record in [measurement["suite"], *measurement["runs"]]:
            assert artifact(tas_evidence, tas_evidence.resolve(record["path"])) == record


@pytest.mark.parametrize(
    "change", ["invalid", "nvml", "cpu_scope", "missing", "nan", "fps", "graph", "gpu", "frames"]
)
def test_candidate_resource_export_rejects_invalid_runs(
    tas_evidence: EvidenceSource,
    change: str,
) -> None:
    path = next(
        tas_evidence.root.glob("*/candidates/vstrt/*/confirmation/performance/run-01/manifest.json")
    )
    run = json.loads(path.read_text())
    metrics = run["measured"]["metrics"]
    if change == "invalid":
        run["status"] = "invalid"
    elif change == "nvml":
        metrics["nvml"]["valid"] = False
    elif change == "cpu_scope":
        metrics["cpu"]["scope"] = "whole-host"
    elif change == "missing":
        del metrics["nvml"]["memory"]["peak_delta_mib"]
    elif change == "nan":
        metrics["cpu"]["average_cores"] = float("nan")
    elif change == "fps":
        metrics["end_to_end_fps"] += 1
    elif change == "graph":
        run["parameters"]["cuda_graph"] = True
    elif change == "frames":
        run["parameters"]["frames"] = 300
    else:
        run["environment"]["gpu"]["name"] = "Other GPU"
    write_json(path, run)
    reseal_selection(tas_evidence, path.parents[6])
    with pytest.raises(PublicationError, match="Candidate|session gpu"):
        publish(tas_evidence)


def test_candidate_resource_export_rejects_cross_stage_suite(tas_evidence: EvidenceSource) -> None:
    path = next(tas_evidence.root.glob("*/selection.json"))
    selection = json.loads(path.read_text())
    selection["candidates"][0]["evidence"] = selection["reconnaissance"][0]["evidence"]
    write_json(path, selection)
    reseal_selection(tas_evidence, path.parent)
    with pytest.raises(PublicationError, match="does not belong to confirmation"):
        publish(tas_evidence)


def test_candidate_resource_export_rejects_changed_tas_resource_summary(
    tas_evidence: EvidenceSource,
) -> None:
    path = next(tas_evidence.root.glob("*/selection.json"))
    selection = json.loads(path.read_text())
    tas = next(item for item in selection["candidates"] if item["implementation"] == "tas")
    tas["median_cpu_cores"] += 1
    selection["winners"]["tas"]["median_cpu_cores"] += 1
    write_json(path, selection)
    reseal_selection(tas_evidence, path.parent)
    with pytest.raises(PublicationError, match="median_cpu_cores changed"):
        publish(tas_evidence)


@pytest.mark.parametrize("change", ("schema", "profile_set", "eligible", "result", "summary"))
def test_publication_rejects_inconsistent_preflight_profiles(
    tas_evidence: EvidenceSource, change: str
) -> None:
    path = next(tas_evidence.root.glob("*/tas-preflight/preflight.json"))
    report = json.loads(path.read_text())
    if change == "schema":
        report["status"] = "complete"
    elif change == "profile_set":
        del report["profiles"]["tas-cpu-ffmpeg"]
    elif change == "eligible":
        report["eligible_candidates"] = []
    elif change == "summary":
        report["profiles"]["tas-cpu-ffmpeg"]["returncode"] = 2
    else:
        result_path = tas_evidence.resolve(report["profiles"]["tas-cpu-ffmpeg"]["result"]["path"])
        write_json(result_path, {"status": "invalid"})
    write_json(path, report)
    reseal_preflight(tas_evidence, path)

    with pytest.raises(PublicationError, match="TAS preflight"):
        publish(tas_evidence)


def test_publication_rejects_changed_tas_runtime_between_rounds(
    tas_evidence: EvidenceSource,
) -> None:
    path = next(tas_evidence.root.glob("*/winner-campaign/test/campaign.json"))
    campaign = json.loads(path.read_text())
    run_path = tas_evidence.resolve(campaign["rounds"][0]["manifests"]["tas"])
    run = json.loads(run_path.read_text())
    for stage in ("warmup", "measured"):
        run[stage]["validation"]["runtime_evidence"]["runtime"]["nelux"] = "different"
    second = tas_evidence.resolve(campaign["rounds"][1]["manifests"]["tas"])
    reseal_campaign(tas_evidence, write_json(second, run))
    with pytest.raises(PublicationError, match="between campaign rounds"):
        publish(tas_evidence)


@pytest.mark.parametrize(
    "kind",
    (
        "campaign",
        "selection",
        "search_state",
        "inference_parity",
        "preprocessing_diagnostic",
        "product_output",
    ),
)
@pytest.mark.parametrize("change", ("content", "missing_hash"))
def test_publication_requires_matrix_artifact_hashes(
    tas_evidence: EvidenceSource, kind: str, change: str
) -> None:
    path = next(tas_evidence.root.glob("*-matrix.json"))
    matrix = json.loads(path.read_text())
    entry = matrix["variants"]["720p"]
    record = entry[kind] if kind in entry else entry["quality"][kind]
    if change == "content":
        artifact_path = tas_evidence.resolve(record["path"])
        report = json.loads(artifact_path.read_text())
        report["status"] = "invalid"
        write_json(artifact_path, report)
    else:
        del record["sha256"]
        write_json(path, matrix)

    with pytest.raises(PublicationError, match="SHA256 changed or is missing"):
        publish(tas_evidence)


@pytest.mark.parametrize("kind", ("inference_parity", "preprocessing_diagnostic", "product_output"))
@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("status", "invalid"),
        ("publishable", False),
        ("variant", "1080p"),
        ("workload_id", "other"),
        ("document_type", "unrelated-report"),
        ("errors", ["failed"]),
    ),
)
def test_publication_rechecks_quality_contract_with_matching_hash(
    tas_evidence: EvidenceSource, kind: str, field: str, value: Any
) -> None:
    matrix_path = next(tas_evidence.root.glob("*-matrix.json"))
    matrix = json.loads(matrix_path.read_text())
    entry = matrix["variants"]["720p"]["quality"]
    path = tas_evidence.resolve(entry[kind]["path"])
    report = json.loads(path.read_text())
    report[field] = value
    write_json(path, report)
    entry[kind] = artifact(tas_evidence, path)
    write_json(matrix_path, matrix)

    with pytest.raises(PublicationError, match=f"{kind} quality evidence is not publishable"):
        publish(tas_evidence)


@pytest.mark.parametrize("kind", ("inference_parity", "preprocessing_diagnostic"))
@pytest.mark.parametrize("field", ("acceptance_gate", "contract_version"))
def test_publication_rechecks_tensor_quality_role(
    tas_evidence: EvidenceSource, kind: str, field: str
) -> None:
    matrix_path = next(tas_evidence.root.glob("*-matrix.json"))
    matrix = json.loads(matrix_path.read_text())
    entry = matrix["variants"]["720p"]["quality"]
    path = tas_evidence.resolve(entry[kind]["path"])
    report = json.loads(path.read_text())
    report[field] = not report[field] if field == "acceptance_gate" else 999
    write_json(path, report)
    entry[kind] = artifact(tas_evidence, path)
    write_json(matrix_path, matrix)

    with pytest.raises(
        PublicationError, match=f"{kind} (acceptance role|contract version) changed"
    ):
        publish(tas_evidence)


def test_publication_binds_capture_hashes_to_verified_inference_report(
    tas_evidence: EvidenceSource,
) -> None:
    path = next(
        tas_evidence.root.glob("*/winner-quality/*/tensor-quality/inference/tas/manifest.json")
    )
    capture = json.loads(path.read_text())
    capture["artifacts"][0]["sha256"] = "0" * 64
    write_json(path, capture)

    with pytest.raises(PublicationError, match="capture SHA256 differs"):
        publish(tas_evidence)


@pytest.mark.parametrize(
    ("component", "field", "value"),
    (
        ("gpu", "name", "Other GPU"),
        ("gpu", "driver_version", "Other driver"),
        ("gpu", "power_limit_w", 450),
        ("cpu", "model", "Other CPU"),
        ("cpu", "logical_cores", 16),
    ),
)
def test_publication_rejects_internally_consistent_matrix_from_another_host(
    tas_evidence: EvidenceSource, component: str, field: str, value: Any
) -> None:
    # Each resolution and its raw runs are consistent. Only cross-model comparison catches this.
    matrix_path = tas_evidence.root / "liveaction_span_madrid-matrix.json"
    matrix = json.loads(matrix_path.read_text())
    if component == "gpu":
        matrix["environment"]["gpu"][field] = value
    for entry in matrix["variants"].values():
        campaign_path = tas_evidence.resolve(entry["campaign"]["path"])
        campaign = json.loads(campaign_path.read_text())
        campaign["environment"][component][field] = value
        for round_value in campaign["rounds"]:
            for name, run_record in round_value["manifests"].items():
                path = tas_evidence.resolve(run_record)
                run = json.loads(path.read_text())
                run["environment"][component][field] = value
                if field == "power_limit_w":
                    run["measured"]["metrics"]["nvml"]["power"]["limit_w"] = value
                write_json(path, run)
                round_value["manifest_sha256"][name] = artifact(tas_evidence, path)["sha256"]
        write_json(campaign_path, campaign)
        entry["campaign"] = artifact(tas_evidence, campaign_path)
    write_json(matrix_path, matrix)

    with pytest.raises(PublicationError, match=f"session {component} differs"):
        publish(tas_evidence)


def test_publication_rejects_matrix_environment_different_from_campaign(
    tas_evidence: EvidenceSource,
) -> None:
    path = next(tas_evidence.root.glob("*-matrix.json"))
    matrix = json.loads(path.read_text())
    matrix["environment"]["gpu"]["power_limit_w"] = 450
    write_json(path, matrix)
    with pytest.raises(PublicationError, match="matrix session environment differs"):
        publish(tas_evidence)


@pytest.mark.parametrize("implementation", ("trtvideo", "vstrt", "tas"))
def test_publication_rejects_raw_run_environment_different_from_campaign(
    tas_evidence: EvidenceSource, implementation: str
) -> None:
    path = next(
        tas_evidence.root.glob(
            f"*/winner-campaign/test/{implementation}/round-01/run-01/manifest.json"
        )
    )
    run = json.loads(path.read_text())
    run["environment"]["gpu"]["name"] = "Other GPU"
    write_json(path, run)
    reseal_campaign(tas_evidence, path)
    with pytest.raises(PublicationError, match="changed GPU"):
        publish(tas_evidence)


@pytest.mark.parametrize(
    "field",
    ("source_revision", "python_version", "torch_version", "tensorrt_version", "nelux_version"),
)
def test_publication_rejects_current_metadata_different_from_measurements(
    tas_evidence: EvidenceSource, tmp_path: Path, field: str
) -> None:
    metadata = json.loads(Path("benchmarks/implementations.json").read_text())
    metadata["implementations"]["tas"][field] = "not-measured"
    path = write_json(tmp_path / "changed-implementations.json", metadata)

    with pytest.raises(PublicationError, match=f"publication metadata {field} differs"):
        build_document(tas_evidence, path)


@pytest.mark.parametrize("field", ("source_revision", "python", "torch", "tensorrt", "nelux"))
def test_publication_rejects_metadata_different_from_native_runtime(
    tas_evidence: EvidenceSource, field: str
) -> None:
    path = next(tas_evidence.root.glob("*/winner-campaign/test/tas/round-01/run-01/manifest.json"))
    run = json.loads(path.read_text())
    for stage in ("warmup", "measured"):
        native = run[stage]["validation"]["runtime_evidence"]
        if field == "source_revision":
            native[field] = "f" * 40
        else:
            native["runtime"][field] = "not-measured"
    for target in path.parents[2].glob("round-*/run-01/manifest.json"):
        write_json(target, run)
    reseal_campaign(tas_evidence, path)
    with pytest.raises(PublicationError, match="differs from native runtime evidence"):
        publish(tas_evidence)


def test_publication_is_portable_to_a_different_evidence_directory(tas_evidence, tmp_path):
    expected = publish(tas_evidence)
    moved = tas_evidence.root.rename(tmp_path / "copy")
    assert publish(EvidenceSource(moved)) == expected


@pytest.mark.parametrize(
    "pattern",
    [
        "*/winner-campaign/test/trtvideo/round-02/run-01/manifest.json",
        "*/winner-campaign/test/campaign.config.json",
        "*/winner-campaign/test/campaign.events.jsonl",
        "*/candidates/tas/*/confirmation/performance/suite.json",
        "*/candidates/vstrt/*/reconnaissance/performance/run-01/manifest.json",
    ],
)
def test_publication_rejects_replaced_bytes_even_with_identical_json(tas_evidence, pattern):
    path = next(tas_evidence.root.glob(pattern))
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(PublicationError, match="SHA256 changed"):
        publish(tas_evidence)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("order", "out of order"),
        ("participant", "changed implementation"),
        ("short_step", "does not cover measured process"),
        ("idle", "idle requirement"),
        ("truncated", "completed steps"),
        ("arguments", "runner arguments"),
        ("profile", "execution profile"),
        ("retry", None),
    ],
)
def test_publisher_replays_campaign_execution_with_fresh_hashes(tas_evidence, change, error):
    path = next(tas_evidence.root.glob("*/winner-campaign/test/campaign.json"))
    campaign = json.loads(path.read_bytes())
    execution = campaign["execution"]
    if change == "order":
        campaign["rounds"][0]["order"].reverse()
    elif change in ("arguments", "profile"):
        config_path = path.parent / CONFIG_NAME
        config = json.loads(config_path.read_bytes())
        if change == "arguments":
            config["implementation_arguments"]["tas"] = "--writer ffmpeg"
            execution["runner_arguments"] = config["implementation_arguments"]
        else:
            config["execution_profile"] = "upstream-default"
        write_json(config_path, config)
        execution["config_sha256"] = artifact(tas_evidence, config_path)["sha256"]
    else:
        log = path.parent / EVENT_LOG_NAME
        events = [json.loads(line) for line in log.read_text().splitlines()]
        if change == "participant":
            events[1]["implementation"] = "tas"
        elif change == "short_step":
            monotonic_events(events, first_duration_ns=1_000_000_000)
        elif change == "idle":
            events[2]["required_idle_seconds"] = 0
        elif change == "truncated":
            events.pop()
        else:
            events.insert(0, {**events[0], "status": "failed", "returncode": 2})
            for attempt, event in enumerate(events, 1):
                event["attempt_index"] = attempt
        log.write_text("".join(json.dumps(event) + "\n" for event in events))
        execution["event_log_sha256"] = artifact(tas_evidence, log)["sha256"]
    refresh_campaign_hash(tas_evidence, write_json(path, campaign))
    if error is None:
        assert publish(tas_evidence)["publishable"]
    else:
        with pytest.raises(PublicationError, match=error):
            publish(tas_evidence)


@pytest.mark.parametrize(
    ("field", "reason"),
    [
        ("fps", "FPS does not match"),
        ("media", "media validation"),
        ("thermal", "invalid throttle"),
        ("cadence", "media timing"),
        ("duration", "media timing"),
        ("gop", "keyframe_interval"),
        ("last_gop", "keyframe_interval"),
        ("vram", "peak_delta_mib"),
        ("interval", "NVML sampling"),
        ("temperature", "GPU temperature"),
        ("power", "GPU power"),
        ("resources", "summary differs from verified runs"),
    ],
)
def test_publisher_recomputes_complete_campaign_even_with_fresh_digests(
    tas_evidence, field, reason
):
    directory = next(tas_evidence.root.glob("*/winner-campaign/test/trtvideo"))
    for path in directory.glob("round-*/run-01/manifest.json"):
        run = json.loads(path.read_text())
        metrics = run["measured"]["metrics"]
        if field == "fps":
            metrics["end_to_end_fps"] = 1
        elif field == "media":
            run["measured"]["validation"]["valid"] = False
        elif field == "thermal":
            metrics["nvml"]["throttle_reasons"] = ["hw_thermal_slowdown"]
        elif field == "cadence":
            run["measured"]["validation"]["observed"]["fps"] = "60/1"
        elif field == "duration":
            run["measured"]["validation"]["observed"]["duration_sec"] = 1
        elif field == "gop":
            run["measured"]["validation"]["observed"].update(
                keyframe_count=1, keyframe_gaps_frames=[]
            )
        elif field == "last_gop":
            run["measured"]["validation"]["observed"]["keyframe_gaps_frames"] = [23] * 41
        elif field == "vram":
            metrics["nvml"]["memory"]["peak_delta_mib"] = 9000
        elif field == "interval":
            run["parameters"]["nvml_sample_interval_ms"] = 10000
            metrics["nvml"].update(max_sample_gap_ms=49000, sample_count=3)
        elif field == "temperature":
            metrics["nvml"]["temperature"]["peak_c"] = 999
        elif field == "power":
            metrics["nvml"]["power"]["limit_w"] = 275
        else:
            metrics["cpu"] = cpu_usage(metrics["wall_time_sec"], cores=2, count=12)
        write_json(path, run)
    reseal_campaign(tas_evidence, directory / "round-01/run-01/manifest.json")
    with pytest.raises(PublicationError, match=reason):
        publish(tas_evidence)


def test_publisher_rejects_stale_median_with_updated_campaign_hash(tas_evidence):
    path = next(tas_evidence.root.glob("*/winner-campaign/test/campaign.json"))
    campaign = json.loads(path.read_text())
    campaign["implementations"]["trtvideo"]["statistics"]["median_fps"] += 1
    refresh_campaign_hash(tas_evidence, write_json(path, campaign))
    with pytest.raises(PublicationError, match="summary differs from verified runs"):
        publish(tas_evidence)


def test_winner_profile_must_match_raw_campaign_even_with_fresh_digests(tas_evidence):
    path = next(tas_evidence.root.glob("*/selection.json"))
    selection = json.loads(path.read_text())
    selection["winners"]["vstrt"]["execution_profile"]["num_streams"] = 8
    write_json(path, selection)
    reseal_selection(tas_evidence, path.parent)
    with pytest.raises(PublicationError, match="winner execution profile differs"):
        publish(tas_evidence)
