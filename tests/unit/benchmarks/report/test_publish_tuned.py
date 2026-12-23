import hashlib
import json
from pathlib import Path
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
from benchmarks.scripts.tuning.matrix import verify_matrix
from tests.unit.benchmarks.video_evidence import (
    SDR_CONVERSION,
    cpu_usage,
    measured_stage,
    monotonic_events,
    telemetry,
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
        "nvml": {
            **telemetry(wall, frames=frames),
            "temperature": {"peak_c": 50},
            "utilization": {"average_gpu_percent": 90},
            "memory": {"peak_delta_mib": 3000, "peak_used_mib": 3500},
        },
    }
    return {
        "status": "valid",
        "errors": [],
        "parameters": params,
        "reproducibility": {"publishable": True, "errors": []},
        "warmup": video_stage(params["warmup_frames"], variant=variant),
        "measured": measured,
    }


def candidate_suite(
    source: EvidenceSource,
    directory: Path,
    candidate: dict[str, Any],
    stage: str,
    variant: str,
    environment: dict[str, Any],
    workload_id: str,
    policy: dict[str, Any],
) -> dict[str, Any]:
    parent = directory / "candidates" / candidate["implementation"] / candidate["candidate_id"]
    parent = parent / stage / "performance"
    parameters = {
        **candidate["execution_profile"],
        "frames": policy["measured_frames"],
        "warmup_frames": policy["warmup_frames"],
        "bitrate_validation": policy["bitrate_validation"],
        "encoder": {"target_bitrate_bps": 60_000_000},
        "nvml_sample_interval_ms": 100,
    }
    contract = {
        "workload_id": workload_id,
        "variant": variant,
        "benchmark_contract_version": 2,
    }
    entries = []
    for index in range(1, 2 if stage == "reconnaissance" else 4):
        run = {
            **contract,
            **performance_run(parameters, candidate["median_fps"], variant),
            "environment": environment,
        }
        path = write_json(parent / f"run-{index:02d}/manifest.json", run)
        entries.append(
            {
                "index": index,
                "status": "valid",
                "manifest": source.canonical(path),
                "end_to_end_fps": candidate["median_fps"],
            }
        )
    path = write_json(
        parent / "suite.json",
        {
            **contract,
            "status": "valid",
            "parameters": parameters,
            "runs": entries,
            "statistics": compute_suite_statistics([candidate["median_fps"]] * len(entries)),
        },
    )
    return {
        **candidate,
        "relative_spread": 0,
        "evidence": {
            "suite": source.canonical(path),
            "suite_sha256": artifact(source, path)["sha256"],
            "run_sha256": [
                artifact(source, source.resolve(entry["manifest"]))["sha256"] for entry in entries
            ],
        },
    }


@pytest.fixture
def tas_evidence(tmp_path: Path) -> EvidenceSource:
    """Small synthetic full publication: no GPU imports or real TAS claims."""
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
    profile = {
        "execution_profile": "tuned",
        "decode_method": "nvdec",
        "writer": "nelux",
        "cuda_graph": True,
    }
    tas = {
        "implementation": "tas",
        "candidate_id": "tas-nvdec-nelux",
        "status": "eligible",
        "execution_profile": profile,
        "runner_arguments": "--decode-method nvdec --writer nelux",
        "median_fps": 10.0,
        "median_cpu_cores": 1.5,
        "median_peak_vram_mib": 3000.0,
    }
    vstrt = {
        "implementation": "vstrt",
        "candidate_id": "vstrt-s1-g0",
        "status": "eligible",
        "execution_profile": {
            "execution_profile": "tuned",
            "num_streams": 1,
            "vapoursynth_threads": "auto",
            "vspipe_requests": "auto",
            "cuda_graph": False,
        },
        "runner_arguments": "--requests auto --num-streams 1 --vs-threads auto --no-cuda-graph",
        "median_fps": 9.0,
    }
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
        reports = winner_reports(
            workload,
            variant,
            {"vstrt": vstrt["execution_profile"], "tas": profile},
            revision,
            captures,
        )
        product_path = write_json(
            quality_root / "product-output/product-output-parity.json", reports["product_output"]
        )
        tensor_paths = {
            report["document_type"]: write_json(
                quality_root / f"tensor-quality/{report['document_type']}.json", report
            )
            for name, report in reports.items()
            if name != "product_output"
        }
        selection = {
            "status": "valid",
            "workload_id": workload_id,
            "variant": variant,
            "benchmark_contract_version": 2,
            "selection_policy": contract["selection"],
            "search": {
                "completion": {"vstrt": "range-exhausted", "tas": "grid-exhausted"},
                "resource_limits": {"vstrt": None, "tas": []},
            },
            "winners": {"vstrt": vstrt, "tas": tas},
            "reconnaissance": [vstrt, tas],
            "candidates": [vstrt, tas],
            "disqualifications": {},
        }
        for key, stage in (("reconnaissance", "reconnaissance"), ("candidates", "confirmation")):
            selection[key] = [
                candidate_suite(
                    source,
                    directory,
                    item,
                    stage,
                    variant,
                    {
                        **hardware,
                        "image": {"repository_revision": revision, "source_dirty": "0"},
                    },
                    workload_id,
                    contract["search"][stage],
                )
                for item in (vstrt, tas)
            ]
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
        profiles = {}
        for decode in ("cpu", "nvdec"):
            for writer in ("ffmpeg", "nelux"):
                candidate_id = f"tas-{decode}-{writer}"
                result = {
                    "schema_version": 1,
                    "identity": identity,
                    "candidate_id": candidate_id,
                    "execution_profile": {**profile, "decode_method": decode, "writer": writer},
                    "status": "valid",
                    "returncode": 0,
                    "errors": [],
                    "evidence": {
                        "preprocessing": artifact(source, tensor_paths["preprocessing-diagnostic"]),
                        "inference": artifact(source, tensor_paths["inference-parity"]),
                        "product_output": artifact(source, product_path),
                    },
                }
                result_path = write_json(
                    directory / f"tas-preflight/{candidate_id}/result.json", result
                )
                profiles[candidate_id] = {**result, "result": artifact(source, result_path)}
        preflight_path = write_json(
            directory / "tas-preflight/preflight.json",
            {
                "schema_version": 1,
                "document_type": "tas-quality-preflight",
                "identity": identity,
                "status": "valid",
                "eligible_candidates": list(profiles),
                "profiles": profiles,
            },
        )
        selection["tas_preflight"] = {
            "path": source.canonical(preflight_path),
            "sha256": hashlib.sha256(preflight_path.read_bytes()).hexdigest(),
        }
        state_path = write_json(
            directory / "search-state.json",
            {
                "status": "complete",
                "tas_preflight": selection["tas_preflight"],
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
            },
        )
        selection["search"].update(artifact(source, state_path))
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
                run["measured"]["validation"]["runtime_evidence"] = {
                    "status": "valid",
                    "errors": [],
                    "source_revision": implementations["tas"]["source_revision"],
                    "adapter_sha256": "c" * 64,
                    "decode_method": "nvdec",
                    "writer": "nelux",
                    "cuda_graph": True,
                    "engine_reused": True,
                    "engine_sha256": "e" * 64,
                    "onnx_sha256": "o" * 64,
                    "runtime": {
                        **{
                            key: implementations["tas"][f"{key}_version"]
                            for key in ("python", "torch", "tensorrt", "nelux")
                        },
                        "ffmpeg": "8",
                    },
                }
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
    assert workload["selection"]["candidates"][1]["median_cpu_cores"] == 1.5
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
    with pytest.raises(PublicationError, match="parameters changed"):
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


def test_publication_rejects_tas_backend_fallback(tas_evidence: EvidenceSource) -> None:
    path = next(tas_evidence.root.glob("*/winner-campaign/test/tas/round-01/run-01/manifest.json"))
    run = json.loads(path.read_text())
    run["measured"]["validation"]["runtime_evidence"]["writer"] = "ffmpeg"
    write_json(path, run)
    reseal_campaign(tas_evidence, path)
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
    path = next(tas_evidence.root.glob("*/tas-preflight/preflight.json"))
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
    path = next(tas_evidence.root.glob("*/tas-preflight/preflight.json"))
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


def test_candidate_resource_medians_come_from_the_matching_stage(
    tas_evidence: EvidenceSource,
) -> None:
    directory = tas_evidence.root / "realesrgan_x2plus_madrid-720p"
    paths = sorted(
        directory.glob("candidates/vstrt/*/confirmation/performance/run-*/manifest.json")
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
    selection["candidates"][1]["median_cpu_cores"] += 1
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
    run["measured"]["validation"]["runtime_evidence"]["runtime"]["nelux"] = "different"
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
    native = run["measured"]["validation"]["runtime_evidence"]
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
