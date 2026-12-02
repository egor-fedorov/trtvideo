import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.scripts.report.publish_tuned import (
    CANONICAL_WORKLOADS,
    EvidenceSource,
    PublicationError,
    _identity_interpretation,
    _intra_session_reproducibility,
    _run_observations,
    _tensor_set_digest,
    _workloads_for_source,
    build_document,
)
from benchmarks.scripts.runtime.suite import compute_suite_statistics
from benchmarks.scripts.tuning.matrix import verify_matrix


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


def test_run_observations_summarize_all_campaign_rounds(tmp_path: Path) -> None:
    source = EvidenceSource(tmp_path)
    manifest_paths = []
    for index, (temperature, capped, reasons) in enumerate(
        ((54, False, ["gpu_idle"]), (58, True, ["sw_power_cap"])),
        start=1,
    ):
        path = tmp_path / f"round-{index:02d}" / "manifest.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "measured": {
                        "metrics": {
                            "nvml": {
                                "temperature": {"peak_c": temperature},
                                "power": {"power_cap_observed": capped},
                                "throttle_reasons": reasons,
                            }
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        manifest_paths.append(source.canonical(path))

    campaign = {
        "rounds": [{"manifests": {"trtvideo": manifest_path}} for manifest_path in manifest_paths]
    }

    assert _run_observations(source, campaign, "trtvideo") == {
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
    }
    contract = {
        "workload_id": workload_id,
        "variant": variant,
        "benchmark_contract_version": 5,
    }
    entries = []
    for index in range(1, 2 if stage == "reconnaissance" else 4):
        run = {
            **contract,
            "status": "valid",
            "errors": [],
            "parameters": parameters,
            "environment": environment,
            "measured": {
                "metrics": {
                    "end_to_end_fps": candidate["median_fps"],
                    "cpu": {
                        "average_cores": 1.5,
                        "accounting": "getrusage(RUSAGE_CHILDREN)",
                        "scope": "measured-child-process-tree",
                    },
                    "nvml": {
                        "valid": True,
                        "errors": [],
                        "memory": {"peak_delta_mib": 3000, "peak_used_mib": 3500},
                    },
                }
            },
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
    return {**candidate, "relative_spread": 0, "evidence": {"suite": source.canonical(path)}}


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
        "runner_arguments": ["--decode-method", "nvdec", "--writer", "nelux"],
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
        "runner_arguments": [],
        "median_fps": 9.0,
    }
    matrices: dict[str, Any] = {}
    for base, _, variant in CANONICAL_WORKLOADS:
        directory = source.root / f"{base}-{variant}"
        workload_id = json.loads(Path(f"benchmarks/workloads/{base}.json").read_text())["id"]
        contract_path = Path("benchmarks/tuning") / (
            "span_candidates.json" if base.startswith("liveaction") else "candidates.json"
        )
        contract = json.loads(contract_path.read_text())
        quality_root = directory / "winner-quality/tas-nvdec-nelux__vstrt-s1-g0"
        comparisons = []
        inference_comparisons = []
        for name in ("vstrt", "tas"):
            capture_path = write_json(
                quality_root / f"tensor-quality/inference/{name}/manifest.json",
                {
                    "implementation": name,
                    "artifacts": [{"stage": "output", "frame_index": 0, "sha256": name * 16}],
                },
            )
            inference_comparisons.append(
                {
                    "implementation": name,
                    "status": "valid",
                    "capture_manifest_sha256": artifact(source, capture_path)["sha256"],
                    "tensors": [
                        {
                            "stage": "output",
                            "metrics": {"p99_abs": 0.001, "rmse": 0.0001, "psnr_db": 60},
                        }
                    ],
                }
            )
            comparisons.append(
                {
                    "implementation": name,
                    "status": "valid",
                    "output_sha256": name * 16,
                    "run_manifest_sha256": name * 16,
                    "metrics": {"psnr": {"average_db": 45, "frames": 1000}, "ssim": {"all": 0.99}},
                }
            )
        product_path = write_json(
            quality_root / "product-output/product-output-parity.json",
            {
                "document_type": "product-output-parity",
                "errors": [],
                "status": "valid",
                "publishable": True,
                "workload_id": workload_id,
                "variant": variant,
                "comparisons": comparisons,
            },
        )
        tensor_paths = {}
        for kind, status in (
            ("inference-parity", "valid"),
            ("preprocessing-diagnostic", "complete"),
        ):
            tensor_paths[kind] = write_json(
                quality_root / f"tensor-quality/{kind}.json",
                {
                    "document_type": kind,
                    "errors": [],
                    "status": status,
                    "publishable": True,
                    "workload_id": workload_id,
                    "variant": variant,
                    "acceptance_gate": kind == "inference-parity",
                    "comparisons": inference_comparisons if kind == "inference-parity" else [],
                    "contract_version": 3,
                    "frame_indices": [0, 499, 999],
                    "thresholds": {},
                },
            )
        selection = {
            "status": "valid",
            "workload_id": workload_id,
            "variant": variant,
            "benchmark_contract_version": 5,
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
        profiles = {}
        for decode in ("cpu", "nvdec"):
            for writer in ("ffmpeg", "nelux"):
                candidate_id = f"tas-{decode}-{writer}"
                result = {
                    "schema_version": 1,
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
                "status": "valid",
                "eligible_candidates": list(profiles),
                "profiles": profiles,
            },
        )
        selection["tas_preflight"] = {
            "path": source.canonical(preflight_path),
            "sha256": hashlib.sha256(preflight_path.read_bytes()).hexdigest(),
        }
        write_json(directory / "selection.json", selection)
        write_json(
            directory / "search-state.json",
            {
                "status": "complete",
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
        campaign: dict[str, Any] = {
            "status": "valid",
            "publishable": True,
            "execution_profile": "tuned",
            "workload_id": workload_id,
            "benchmark_contract_version": 5,
            "variant": variant,
            "environment": {"repository_revision": revision, **hardware},
            "parameters": {
                "execution_profiles": {"vstrt": vstrt["execution_profile"], "tas": profile},
                "tensor_quality_contract_version": 3,
            },
            "assets": {"onnx_sha256": "o" * 64},
            "implementations": {},
            "rounds": [],
        }
        manifests = {}
        for name, fps in (("trtvideo", 11), ("vstrt", 9), ("tas", 10)):
            # Same engine bytes are legitimate; image/run/capture provenance remains separate.
            environment = {
                "image": {"repository_revision": revision, "id": name, "source_dirty": "0"},
                "software": {"python": "3.12"},
                "implementation": implementations.get(name, {}),
                **hardware,
            }
            run: dict[str, Any] = {
                "status": "valid",
                "started_at_utc": "2026-09-06T00:00:00Z",
                "environment": environment,
                "assets": {"engine_manifest": {"sha256": "m" * 64}},
                "measured": {
                    "validation": {},
                    "metrics": {
                        "nvml": {
                            "temperature": {"peak_c": 50},
                            "power": {"power_cap_observed": False},
                            "throttle_reasons": [],
                        }
                    },
                },
            }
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
            run_path = write_json(
                directory / f"winner-campaign/test/{name}/round-01/run-01/manifest.json", run
            )
            manifests[name] = source.canonical(run_path)
            statistics: dict[str, Any] = {
                f"median_{metric}": 1.0
                for metric in (
                    "wall_time_sec",
                    "startup_sec",
                    "steady_state_frame_loop_sec",
                    "finalize_mux_sec",
                    "cpu_cores",
                    "cpu_capacity_percent",
                    "gpu_utilization_percent",
                    "power_w",
                    "joules_per_frame",
                    "peak_vram_mib",
                    "output_bitrate_mbps",
                    "output_size_mib",
                )
            }
            statistics.update(
                median_fps=fps,
                values_fps=[fps],
                relative_spread=0,
                median_lifecycle_intervals_sec={},
            )
            campaign["implementations"][name] = {
                "product": name,
                "image_id": name,
                "engine_sha256": "e" * 64,
                "relative_to_trtvideo_percent": 0,
                "statistics": statistics,
                "stability": {},
            }
        campaign["rounds"] = [{"manifests": manifests}]
        campaign_path = write_json(directory / "winner-campaign/test/campaign.json", campaign)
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
            "quality": {
                "inference_parity": artifact(source, tensor_paths["inference-parity"]),
                "preprocessing_diagnostic": artifact(
                    source, tensor_paths["preprocessing-diagnostic"]
                ),
                "product_output": artifact(source, product_path),
            },
        }
    for base, matrix in matrices.items():
        write_json(source.root / f"{base}-matrix.json", matrix)
    return source


def publish(source: EvidenceSource) -> dict[str, Any]:
    return build_document(source, Path("benchmarks/implementations.json"))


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
                    "campaign": entry["campaign"],
                    "quality": entry["quality"],
                },
            )
        write_json(matrix_path, verify_matrix(root=tmp_path, campaign_reports=wrappers))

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
    with pytest.raises(PublicationError, match="native execution differs"):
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
    selection_path = path.parent.parent / "selection.json"
    selection = json.loads(selection_path.read_text())
    selection["tas_preflight"] = artifact(tas_evidence, path)
    write_json(selection_path, selection)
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
        run["measured"]["metrics"]["cpu"]["average_cores"] = cores
        run["measured"]["metrics"]["nvml"]["memory"].update(
            peak_delta_mib=vram,
            peak_used_mib=vram + 500,
        )
        write_json(path, run)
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
    with pytest.raises(PublicationError, match="Candidate|session gpu"):
        publish(tas_evidence)


def test_candidate_resource_export_rejects_cross_stage_suite(tas_evidence: EvidenceSource) -> None:
    path = next(tas_evidence.root.glob("*/selection.json"))
    selection = json.loads(path.read_text())
    selection["candidates"][0]["evidence"] = selection["reconnaissance"][0]["evidence"]
    write_json(path, selection)
    with pytest.raises(PublicationError, match="does not belong to confirmation"):
        publish(tas_evidence)


def test_candidate_resource_export_rejects_changed_tas_resource_summary(
    tas_evidence: EvidenceSource,
) -> None:
    path = next(tas_evidence.root.glob("*/selection.json"))
    selection = json.loads(path.read_text())
    selection["candidates"][1]["median_cpu_cores"] += 1
    write_json(path, selection)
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
    selection_path = path.parent.parent / "selection.json"
    selection = json.loads(selection_path.read_text())
    selection["tas_preflight"] = artifact(tas_evidence, path)
    write_json(selection_path, selection)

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
    second = write_json(run_path.with_name("changed.json"), run)
    campaign["rounds"].append(
        {
            "manifests": {
                **campaign["rounds"][0]["manifests"],
                "tas": tas_evidence.canonical(second),
            }
        }
    )
    write_json(path, campaign)
    refresh_campaign_hash(tas_evidence, path)
    with pytest.raises(PublicationError, match="between campaign rounds"):
        publish(tas_evidence)


@pytest.mark.parametrize(
    "kind", ("campaign", "inference_parity", "preprocessing_diagnostic", "product_output")
)
@pytest.mark.parametrize("change", ("content", "missing_hash"))
def test_publication_requires_matrix_artifact_hashes(
    tas_evidence: EvidenceSource, kind: str, change: str
) -> None:
    path = next(tas_evidence.root.glob("*-matrix.json"))
    matrix = json.loads(path.read_text())
    entry = matrix["variants"]["720p"]
    record = entry["campaign"] if kind == "campaign" else entry["quality"][kind]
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
            for run_record in round_value["manifests"].values():
                path = tas_evidence.resolve(run_record)
                run = json.loads(path.read_text())
                run["environment"][component][field] = value
                write_json(path, run)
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
    with pytest.raises(PublicationError, match="session gpu differs"):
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
    write_json(path, run)

    with pytest.raises(PublicationError, match="differs from native runtime evidence"):
        publish(tas_evidence)
