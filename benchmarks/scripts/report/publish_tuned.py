"""Build a compact, privacy-reviewed tuned result from raw benchmark evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

from benchmarks.scripts.campaign.core import (
    CONFIG_NAME,
    EVENT_LOG_NAME,
    ROUND_ORDERS,
    CampaignEventError,
    load_campaign_config_snapshot,
    load_events_snapshot,
    validate_complete_event_log,
)
from benchmarks.scripts.campaign.results import summarize_rounds
from benchmarks.scripts.contracts.manifest import (
    ManifestContractError,
    benchmark_output_size,
    clean_build_flag,
    validate_video_measurement,
)
from benchmarks.scripts.contracts.numbers import is_finite_number, is_integer
from benchmarks.scripts.contracts.repeatability import verify_repeats
from benchmarks.scripts.contracts.winner_quality import (
    WINNER_QUALITY_TYPES,
    validate_selection,
    validate_winner_quality,
    winner_contract,
)
from benchmarks.scripts.quality.preflight_tas import (
    PROFILES,
    PreflightError,
    validate_preflight_summary,
)
from benchmarks.scripts.runtime.io import (
    read_json_object,
    read_json_snapshot,
    read_verified_json,
)
from benchmarks.scripts.runtime.suite import compute_suite_statistics
from benchmarks.scripts.tuning.adaptive import resource_medians
from benchmarks.scripts.workflow.matrix import load_workflow_matrix
from trtvideo.artifacts import write_atomic_text

CANONICAL_ROOT = PurePosixPath("artefacts/benchmarks/comparative/tuning")
DEFAULT_OUTPUT = Path("benchmarks/results/rtx-3090/tuned.json")
DEFAULT_IMPLEMENTATIONS = Path("benchmarks/implementations.json")
ACTIVE_IMPLEMENTATIONS = ("trtvideo", "vstrt", "tas")
EXTERNAL_IMPLEMENTATIONS = ("vstrt", "tas")
CANONICAL_WORKLOADS = (
    ("realesrgan_x2plus_madrid", "RealESRGAN_x2plus", "720p"),
    ("realesrgan_x2plus_madrid", "RealESRGAN_x2plus", "1080p"),
    ("liveaction_span_madrid", "SPAN", "720p"),
    ("liveaction_span_madrid", "SPAN", "1080p"),
)


class PublicationError(RuntimeError):
    """Raw evidence is incomplete, inconsistent, or not publishable."""


class EvidenceSource:
    """Resolve copied raw evidence while retaining canonical artifact paths."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def canonical(self, path: Path) -> str:
        try:
            relative = path.resolve().relative_to(self.root)
        except ValueError as exc:
            raise PublicationError(f"Artifact path escapes tuned evidence: {path}") from exc
        return str(CANONICAL_ROOT / PurePosixPath(relative.as_posix()))

    def resolve(self, path: str) -> Path:
        try:
            relative = PurePosixPath(path).relative_to(CANONICAL_ROOT)
        except ValueError as exc:
            raise PublicationError(f"Artifact path escapes tuned evidence: {path}") from exc
        resolved = (self.root / Path(*relative.parts)).resolve()
        if not resolved.is_relative_to(self.root):
            raise PublicationError(f"Artifact path escapes tuned evidence: {path}")
        return resolved


def _workloads_for_source(source: EvidenceSource) -> tuple[tuple[str, str, str], ...]:
    """Require the complete canonical Madrid workload contract."""
    missing = [
        f"{base}-matrix.json"
        for base in dict.fromkeys(base for base, _, _ in CANONICAL_WORKLOADS)
        if not (source.root / f"{base}-matrix.json").is_file()
    ]
    if missing:
        raise PublicationError(
            "Tuned evidence does not contain the complete canonical Madrid matrix: "
            + ", ".join(missing)
        )
    return CANONICAL_WORKLOADS


def _verified_artifact(
    source: EvidenceSource, record: Any, *, label: str
) -> tuple[Path, dict[str, Any]]:
    if not isinstance(record, dict) or not isinstance(record.get("path"), str):
        raise PublicationError(f"{label} evidence is missing")
    path = source.resolve(record["path"])
    return path, read_verified_json(
        path, sha256=record.get("sha256"), label=label, error=PublicationError
    )


def _check_session_environment(
    actual: dict[str, Any], expected: dict[str, Any], *, label: str
) -> None:
    # These are the same immutable environment fields compared by campaign aggregation.
    for key in ("repository_revision", "gpu", "cpu"):
        if not expected.get(key) or actual.get(key) != expected[key]:
            raise PublicationError(f"{label} session {key} differs or is missing")


def _identity_interpretation(identities: list[dict[str, Any]]) -> str:
    tensors_identical = all(item["candidate_tensor_sha256_sets_identical"] for item in identities)
    outputs_identical = all(item["candidate_mp4_sha256_identical"] for item in identities)
    if tensors_identical and outputs_identical:
        return "Independent external captures are byte-identical for every published workload."
    return (
        "Identity is reported per workload. External implementations use independent "
        "captures and separately built TensorRT engines; "
        "non-identical outputs remain publishable only when the numerical inference "
        "and decoded-product quality gates pass."
    )


def _candidate_measurement(
    source: EvidenceSource,
    value: dict[str, Any],
    *,
    directory: Path,
    stage: str,
    campaign: dict[str, Any],
    policy: dict[str, Any],
    output_size: tuple[int, int],
) -> dict[str, Any]:
    """Bind resource medians to the exact runs that produced the candidate FPS."""
    suite_path = source.resolve(value.get("evidence", {}).get("suite", ""))
    expected = directory / "candidates" / value["implementation"] / value["candidate_id"]
    if suite_path != expected / stage / "performance/suite.json":
        raise PublicationError(f"Candidate suite does not belong to {stage}: {suite_path}")
    evidence = value["evidence"]
    suite = read_verified_json(
        suite_path,
        sha256=evidence.get("suite_sha256"),
        label="Candidate suite",
        error=PublicationError,
    )
    if suite.get("status") != "valid" or suite.get("errors") or not suite.get("runs"):
        raise PublicationError(f"Candidate suite is not valid: {suite_path}")
    digests = evidence.get("run_sha256")
    if not isinstance(digests, list) or len(digests) != len(suite["runs"]):
        raise PublicationError(f"Candidate run hashes are missing or incomplete: {suite_path}")
    parameters = suite["parameters"]
    profile = value["execution_profile"]
    manifests, records, fps = [], [], []
    for index, entry in enumerate(suite["runs"], start=1):
        path = source.resolve(entry["manifest"])
        if (
            path != suite_path.parent / f"run-{index:02d}/manifest.json"
            or entry.get("index") != index
            or entry.get("status") != "valid"
        ):
            raise PublicationError(f"Candidate suite run changed: {path}")
        run = read_verified_json(
            path, sha256=digests[index - 1], label="Candidate run", error=PublicationError
        )
        if run.get("status") != "valid" or run.get("errors"):
            raise PublicationError(f"Candidate run is not valid: {path}")
        for key in ("workload_id", "variant", "benchmark_contract_version"):
            if suite.get(key) != campaign[key] or run.get(key) != campaign[key]:
                raise PublicationError(f"Candidate run {key} changed: {path}")
        if any(
            parameters.get(key) != expected_value or run["parameters"].get(key) != expected_value
            for key, expected_value in {
                **profile,
                "frames": policy["measured_frames"],
                "warmup_frames": policy["warmup_frames"],
            }.items()
        ):
            raise PublicationError(f"Candidate run parameters changed: {path}")
        environment = run["environment"]
        image = environment["image"]
        _check_session_environment(
            {**environment, "repository_revision": image.get("repository_revision")},
            campaign["environment"],
            label=str(path),
        )
        if not clean_build_flag(image.get("source_dirty")):
            raise PublicationError(f"Candidate run was built from dirty source: {path}")
        metrics = run["measured"]["metrics"]
        nvml, cpu = metrics.get("nvml", {}), metrics.get("cpu", {})
        if (
            nvml.get("valid") is not True
            or nvml.get("errors")
            or cpu.get("accounting") != "getrusage(RUSAGE_CHILDREN)"
            or cpu.get("scope") != "measured-child-process-tree"
        ):
            raise PublicationError(f"Candidate resource accounting is invalid: {path}")
        try:
            rate = validate_video_measurement(
                run, bitrate_validation=policy["bitrate_validation"], output_size=output_size
            )
        except ManifestContractError as exc:
            raise PublicationError(f"Candidate run {path}: {exc}") from exc
        if entry.get("end_to_end_fps") != rate:
            raise PublicationError(f"Candidate run FPS changed: {path}")
        fps.append(rate)
        manifests.append(run)
        records.append({"path": source.canonical(path), "sha256": digests[index - 1]})
    try:
        verify_repeats(manifests, label=str(suite_path))
    except ManifestContractError as exc:
        raise PublicationError(str(exc)) from exc
    statistics = compute_suite_statistics(fps)
    if any(suite["statistics"].get(key) != val for key, val in statistics.items()) or any(
        value.get(key) != statistics[key] for key in ("median_fps", "relative_spread")
    ):
        raise PublicationError(f"Candidate FPS statistics changed: {suite_path}")
    try:
        vram, cores = resource_medians(manifests)
    except ValueError as exc:
        raise PublicationError(f"Candidate resources are invalid: {suite_path}: {exc}") from exc
    for key, val in (("median_peak_vram_mib", vram), ("median_cpu_cores", cores)):
        if key in value and value[key] != val:
            raise PublicationError(f"Candidate {key} changed: {suite_path}")
    return {
        "median_cpu_cores": cores,
        "median_peak_vram_mib": vram,
        "resource_measurement": {
            "stage": stage,
            "frames_per_run": parameters["frames"],
            "run_count": len(manifests),
            "cpu_accounting": "getrusage(RUSAGE_CHILDREN)",
            "cpu_scope": "measured-child-process-tree",
            "vram_metric": "peak_delta_mib",
            "suite": {"path": source.canonical(suite_path), "sha256": evidence["suite_sha256"]},
            "runs": records,
        },
    }


def _compact_candidate(
    source: EvidenceSource,
    value: dict[str, Any],
    *,
    directory: Path,
    stage: str,
    campaign: dict[str, Any],
    policy: dict[str, Any],
    output_size: tuple[int, int],
) -> dict[str, Any]:
    result = {
        "candidate_id": value["candidate_id"],
        "implementation": value["implementation"],
        "status": value["status"],
        "execution_profile": value["execution_profile"],
        "runner_arguments": value["runner_arguments"],
        "median_fps": value.get("median_fps"),
        "relative_spread": value.get("relative_spread"),
        "errors": value.get("errors", []),
    }
    for key in ("evidence", "median_cpu_cores", "median_peak_vram_mib"):
        if key in value:
            result[key] = value[key]
    if value["status"] == "eligible":
        result.update(
            _candidate_measurement(
                source,
                value,
                directory=directory,
                stage=stage,
                campaign=campaign,
                policy=policy,
                output_size=output_size,
            )
        )
    return result


def _check_preflight_identity(
    identity: dict[str, Any],
    first: dict[str, dict[str, Any]],
) -> None:
    project = first["trtvideo"]
    session = {
        **identity["environment"],
        "repository_revision": identity.get("repository_revision"),
    }
    _check_session_environment(
        session,
        {
            **project["environment"],
            "repository_revision": project["environment"]["image"]["repository_revision"],
        },
        label="TAS preflight",
    )
    native = first["tas"]["measured"]["validation"].get("runtime_evidence", {})
    if not isinstance(native, dict):
        raise PublicationError("TAS result lacks native runtime evidence")
    for key, expected in (
        ("workload_id", project["workload_id"]),
        ("variant", project["variant"]),
    ):
        if not expected or identity.get(key) != expected:
            raise PublicationError(f"TAS preflight {key} differs from campaign")
    for key, expected in (
        ("tas_revision", native.get("source_revision")),
        ("adapter_sha256", native.get("adapter_sha256")),
    ):
        if not expected or identity.get(key) != expected:
            raise PublicationError(f"TAS preflight {key} differs from native runtime evidence")
    # Runner parameters use container device zero; only NVML records the host index.
    gpu = identity.get("gpu_id")
    if not is_integer(gpu) or gpu < 0 or gpu != project["environment"]["gpu"].get("index"):
        raise PublicationError("TAS preflight GPU id differs from campaign")
    images, files = identity.get("images"), identity.get("files")
    if not isinstance(images, dict) or not isinstance(files, dict):
        raise PublicationError("TAS preflight lacks image or file identities")
    for name, run in first.items():
        image = images.get(name)
        if not isinstance(image, dict) or image.get("id") != run["environment"]["image"]["id"]:
            raise PublicationError(f"TAS preflight {name} image differs from campaign")
        for key in ("workload_manifest", "input", "onnx", "engine", "engine_manifest"):
            file_key = "tas_" + key if name == "tas" and key.startswith("engine") else key
            record = files.get(file_key)
            expected = run["assets"].get(key, {}).get("sha256")
            if not expected or not isinstance(record, dict) or record.get("sha256") != expected:
                raise PublicationError(f"TAS preflight {file_key} SHA256 differs from campaign")


def _compact_tas_preflight(
    source: EvidenceSource,
    record: dict[str, Any],
    *,
    directory: Path,
    first: dict[str, dict[str, Any]],
    winner: str,
) -> dict[str, Any]:
    path, report = _verified_artifact(source, record, label="TAS preflight")
    if path != directory / "tas-preflight/preflight.json":
        raise PublicationError(f"Unexpected TAS preflight path: {path}")
    try:
        identity = validate_preflight_summary(report)
    except PreflightError as exc:
        raise PublicationError(f"TAS preflight: {exc}: {path}") from exc
    _check_preflight_identity(identity, first)
    if winner not in report["eligible_candidates"]:
        raise PublicationError("TAS preflight did not qualify the selected winner")
    candidates = []
    for candidate_id in PROFILES:
        profile = report["profiles"][candidate_id]
        result_path, result = _verified_artifact(
            source, profile.get("result"), label=f"TAS preflight {candidate_id} result"
        )
        if result_path != path.parent / candidate_id / "result.json" or result != {
            key: value for key, value in profile.items() if key != "result"
        }:
            raise PublicationError(f"TAS preflight profile summary changed: {candidate_id}")
        valid = profile["status"] == "valid"
        quality = {}
        for name, public_name, status in (
            ("preprocessing", "preprocessing_diagnostic", "complete"),
            ("inference", "inference_parity", "valid"),
            ("product_output", "product_output", "valid"),
        ):
            evidence = profile.get("evidence", {}).get(name)
            if evidence is None and not valid and name == "product_output":
                continue
            _, quality_report = _verified_artifact(
                source, evidence, label=f"TAS preflight {candidate_id} {name}"
            )
            if (valid or name == "preprocessing") and quality_report.get("status") != status:
                raise PublicationError(
                    f"TAS preflight quality status changed: {candidate_id}/{name}"
                )
            quality[public_name] = evidence
        candidates.append(
            {
                "candidate_id": candidate_id,
                "execution_profile": profile["execution_profile"],
                "status": profile["status"],
                "quality": quality,
                "errors": profile["errors"],
                "result": profile["result"],
            }
        )
    return {
        "path": source.canonical(path),
        "sha256": record["sha256"],
        "status": report["status"],
        "eligible_candidates": report["eligible_candidates"],
        "candidates": candidates,
    }


def _optional_min(values: list[Any]) -> float | None:
    numeric = [float(value) for value in values if is_finite_number(value)]
    return min(numeric) if numeric else None


def _optional_max(values: list[Any]) -> float | None:
    numeric = [float(value) for value in values if is_finite_number(value)]
    return max(numeric) if numeric else None


def _compact_inference(
    report: dict[str, Any],
    record: dict[str, str],
) -> dict[str, Any]:
    comparisons = []
    for comparison in report["comparisons"]:
        tensors = [item for item in comparison["tensors"] if item["stage"] == "output"]
        comparisons.append(
            {
                "implementation": comparison["implementation"],
                "status": comparison["status"],
                "max_p99_abs": _optional_max([item["metrics"]["p99_abs"] for item in tensors]),
                "max_rmse": _optional_max([item["metrics"]["rmse"] for item in tensors]),
                "min_psnr_db": _optional_min([item["metrics"]["psnr_db"] for item in tensors]),
            }
        )
    return {
        **record,
        "status": report["status"],
        "contract_version": report["contract_version"],
        "frame_indices": report["frame_indices"],
        "thresholds": report["thresholds"],
        "comparisons": comparisons,
    }


def _compact_preprocessing(
    report: dict[str, Any],
    record: dict[str, str],
) -> dict[str, Any]:
    comparisons = []
    for comparison in report["comparisons"]:
        tensors = comparison["tensors"]
        candidate_statistics = [item["candidate_statistics"] for item in tensors]
        comparisons.append(
            {
                "implementation": comparison["implementation"],
                "status": comparison["status"],
                "max_p99_abs": _optional_max([item["metrics"]["p99_abs"] for item in tensors]),
                "max_rmse": _optional_max([item["metrics"]["rmse"] for item in tensors]),
                "min_psnr_db": _optional_min([item["metrics"]["psnr_db"] for item in tensors]),
                "max_outside_unit_interval_fraction": _optional_max(
                    [item["outside_unit_interval_fraction"] for item in candidate_statistics]
                ),
                "observed_min": _optional_min([item["min"] for item in candidate_statistics]),
                "observed_max": _optional_max([item["max"] for item in candidate_statistics]),
            }
        )
    return {
        **record,
        "status": report["status"],
        "acceptance_gate": False,
        "contract_version": report["contract_version"],
        "frame_indices": report["frame_indices"],
        "comparisons": comparisons,
    }


def _compact_product_output(
    report: dict[str, Any],
    record: dict[str, str],
) -> dict[str, Any]:
    return {
        **record,
        "status": report["status"],
        "comparisons": [
            {
                "implementation": item["implementation"],
                "status": item["status"],
                "psnr_average_db": item["metrics"]["psnr"]["average_db"],
                "ssim": item["metrics"]["ssim"]["all"],
                "compared_frames": item["metrics"]["psnr"]["frames"],
            }
            for item in report["comparisons"]
        ],
    }


def _verify_campaign_execution(
    source: EvidenceSource,
    directory: Path,
    campaign: dict[str, Any],
    winners: dict[str, Any],
    *,
    rounds: list[dict[str, dict[str, Any]]],
    idle_seconds: float,
) -> None:
    execution = campaign.get("execution")
    config_path, log_path = directory / CONFIG_NAME, directory / EVENT_LOG_NAME
    if not isinstance(execution, dict) or (
        execution.get("config") != source.canonical(config_path)
        or execution.get("event_log") != source.canonical(log_path)
    ):
        raise PublicationError("Unexpected campaign execution evidence paths")
    try:
        config, config_digest = load_campaign_config_snapshot(config_path)
        events, log_digest = load_events_snapshot(log_path)
        for key, digest in (("config", config_digest), ("event_log", log_digest)):
            if execution.get(f"{key}_sha256") != digest:
                raise PublicationError(f"Campaign {key} SHA256 changed: {directory}")
        validate_complete_event_log(events, rounds=rounds, idle_seconds=idle_seconds)
    except CampaignEventError as exc:
        raise PublicationError(f"Invalid campaign execution: {exc}") from exc
    if (
        config.execution_profile != "tuned"
        or execution.get("runner_arguments") != config.implementation_arguments
        or any(
            not isinstance(winners.get(name), dict)
            or winners[name].get("runner_arguments") != arguments
            for name, arguments in config.implementation_arguments.items()
        )
    ):
        raise PublicationError("Campaign execution profile or runner arguments changed")


def _campaign_rounds(
    source: EvidenceSource,
    path: Path,
    campaign: dict[str, Any],
    workload: dict[str, Any],
    workload_sha: str,
    winners: dict[str, Any],
) -> list[dict[str, dict[str, Any]]]:
    rows = campaign.get("rounds")
    if not isinstance(rows, list) or len(rows) not in {3, 5}:
        raise PublicationError("Campaign requires 3 or 5 complete rounds")
    rounds = []
    for index, row in enumerate(rows, 1):
        if (
            not isinstance(row, dict)
            or not is_integer(row.get("index"))
            or row["index"] != index
            or row.get("order") != list(ROUND_ORDERS[index])
            or not isinstance(row.get("manifests"), dict)
            or set(row["manifests"]) != set(ACTIVE_IMPLEMENTATIONS)
            or not isinstance(row.get("manifest_sha256"), dict)
        ):
            raise PublicationError(f"Campaign round {index} is incomplete or out of order")
        runs = {}
        for name, reference in row["manifests"].items():
            run_path = source.resolve(reference)
            if run_path != path.parent / name / f"round-{index:02d}/run-01/manifest.json":
                raise PublicationError(f"Unexpected {name} campaign manifest: {run_path}")
            run = read_verified_json(
                run_path,
                sha256=row.get("manifest_sha256", {}).get(name),
                label=f"{name} round {index}",
                error=PublicationError,
            )
            if run.get("assets", {}).get("workload_manifest", {}).get("sha256") != workload_sha:
                raise PublicationError(f"Canonical workload changed: {run_path}")
            runs[name] = run
        rounds.append(runs)
    _verify_campaign_execution(
        source,
        path.parent,
        campaign,
        winners,
        rounds=rounds,
        idle_seconds=workload["benchmark"]["idle_seconds"],
    )
    try:
        _, results, _ = summarize_rounds(
            rounds,
            workload=workload,
            idle_seconds=campaign["parameters"]["idle_seconds"],
            execution_profile="tuned",
        )
    except ManifestContractError as exc:
        raise PublicationError(f"{path}: {exc}") from exc
    for key, value in results.items():
        if campaign.get(key) != value:
            raise PublicationError(f"Campaign summary differs from verified runs ({key}): {path}")
    return rounds


def _run_observations(manifests: list[dict[str, Any]]) -> dict[str, Any]:
    nvml = [manifest["measured"]["metrics"]["nvml"] for manifest in manifests]
    return {
        "peak_temperature_c": max(item["temperature"]["peak_c"] for item in nvml),
        "power_cap_observed": any(item["power"]["power_cap_observed"] for item in nvml),
        "throttle_reasons": sorted(
            {reason for item in nvml for reason in item["throttle_reasons"]}
        ),
    }


def _compact_result(
    rounds: list[dict[str, dict[str, Any]]],
    campaign: dict[str, Any],
    implementation: str,
    value: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    statistics = value["statistics"]
    runs = [row[implementation] for row in rounds]
    for row, run in zip(campaign["rounds"], runs, strict=True):
        path = row["manifests"][implementation]
        if implementation in EXTERNAL_IMPLEMENTATIONS:
            recorded = run["environment"].get("implementation", {})
            for key, expected in metadata.items():
                if key != "product" and recorded.get(key) != expected:
                    raise PublicationError(
                        f"{implementation} publication metadata {key} differs from run: {path}"
                    )
    first_run = runs[0]
    runtime = {
        "image": first_run["environment"]["image"],
        "software": first_run["environment"]["software"],
    }
    if implementation == "tas":
        native = first_run["measured"]["validation"].get("runtime_evidence", {})
        if native.get("status") != "valid" or native.get("errors") != []:
            raise PublicationError("TAS result lacks valid native runtime evidence")
        profile = campaign["parameters"]["execution_profiles"][implementation]
        expected = {
            "decode_method": profile["decode_method"],
            "writer": profile["writer"],
            "cuda_graph": True,
            "engine_reused": True,
            "engine_sha256": value["engine_sha256"],
            "onnx_sha256": campaign["assets"]["onnx_sha256"],
        }
        if any(native.get(key) != expected_value for key, expected_value in expected.items()):
            raise PublicationError("TAS native execution differs from the selected campaign")
        if any(run["measured"]["validation"].get("runtime_evidence") != native for run in runs[1:]):
            raise PublicationError("TAS native runtime evidence changed between campaign rounds")
        if native.get("source_revision") != metadata["source_revision"]:
            raise PublicationError("TAS source_revision differs from native runtime evidence")
        for name in ("python", "torch", "tensorrt", "nelux", "ffmpeg"):
            key = f"{name}_version"
            if key in metadata and native.get("runtime", {}).get(name) != metadata[key]:
                raise PublicationError(f"TAS {key} differs from native runtime evidence")
        runtime["software"] = native["runtime"]
        runtime["native_execution"] = {
            key: native[key]
            for key in (
                "source_revision",
                "adapter_sha256",
                "decode_method",
                "writer",
                "cuda_graph",
                "engine_reused",
                "engine_sha256",
                "onnx_sha256",
            )
        }
    return {
        "implementation": implementation,
        "product": value["product"],
        "image_id": value["image_id"],
        "engine_sha256": value["engine_sha256"],
        "relative_to_trtvideo_percent": value["relative_to_trtvideo_percent"],
        "fps_median": statistics["median_fps"],
        "fps_runs": statistics["values_fps"],
        "luma_murmur3_sequence_sha256": value["luma_murmur3_sequence_sha256"],
        "fps_spread": statistics["relative_spread"],
        "wall_sec": statistics["median_wall_time_sec"],
        "startup_sec": statistics["median_startup_sec"],
        "steady_state_sec": statistics["median_steady_state_frame_loop_sec"],
        "finalize_sec": statistics["median_finalize_mux_sec"],
        "cpu_cores": statistics["median_cpu_cores"],
        "cpu_capacity_percent": statistics["median_cpu_capacity_percent"],
        "gpu_util_percent": statistics["median_gpu_utilization_percent"],
        "power_w": statistics["median_power_w"],
        "joules_per_frame": statistics["median_joules_per_frame"],
        "peak_vram_mib": statistics["median_peak_vram_mib"],
        "output_bitrate_mbps": statistics["median_output_bitrate_mbps"],
        "output_size_mib": statistics["median_output_size_mib"],
        "lifecycle_intervals_sec": statistics["median_lifecycle_intervals_sec"],
        "session_observations": _run_observations(runs),
        "stability": value["stability"],
        "execution_profile": campaign["parameters"]["execution_profiles"].get(
            implementation, {"execution_profile": campaign["execution_profile"]}
        ),
        "runtime": runtime,
        "engine_manifest_sha256": first_run.get("assets", {})
        .get("engine_manifest", {})
        .get("sha256"),
        "run_evidence": [
            {
                "path": row["manifests"][implementation],
                "sha256": row["manifest_sha256"][implementation],
            }
            for row in campaign["rounds"]
        ],
    }


def _intra_session_reproducibility(
    selection: dict[str, Any],
    campaign: dict[str, Any],
) -> dict[str, Any]:
    comparisons = []
    for implementation in selection["winners"]:
        confirmation_fps = float(selection["winners"][implementation]["median_fps"])
        final_fps = float(campaign["implementations"][implementation]["statistics"]["median_fps"])
        comparisons.append(
            {
                "implementation": implementation,
                "confirmation_fps": confirmation_fps,
                "final_campaign_fps": final_fps,
                "delta_percent": (final_fps / confirmation_fps - 1.0) * 100.0,
            }
        )
    return {
        "scope": "Selected external profiles measured independently within one session",
        "comparisons": comparisons,
        "max_absolute_delta_percent": max(
            abs(float(item["delta_percent"])) for item in comparisons
        ),
    }


def _tensor_set_digest(manifest: dict[str, Any]) -> str:
    records = sorted(
        (str(item["stage"]), int(item["frame_index"]), str(item["sha256"]))
        for item in manifest["artifacts"]
    )
    payload = "".join(f"{stage}\t{index}\t{sha}\n" for stage, index, sha in records)
    return hashlib.sha256(payload.encode()).hexdigest()


def _output_identity(
    source: EvidenceSource,
    base: str,
    workload_name: str,
    variant: str,
    winners: dict[str, Any],
    product_report: dict[str, Any],
    inference_report: dict[str, Any],
) -> dict[str, Any]:
    winner_key = "__".join(winners[name]["candidate_id"] for name in sorted(winners))
    quality_root = source.root / f"{base}-{variant}" / "winner-quality" / winner_key
    tensor_root = quality_root / "tensor-quality"
    capture_paths = {
        name: tensor_root / "inference" / name / "manifest.json" for name in sorted(winners)
    }
    captures = {}
    hashes = {}
    for name, path in capture_paths.items():
        capture, digest = read_json_snapshot(
            source.resolve(source.canonical(path)), error=PublicationError
        )
        captures[name] = capture
        hashes[name] = digest
        if not any(
            item["implementation"] == capture["implementation"]
            and item.get("capture_manifest_sha256") == digest
            for item in inference_report["comparisons"]
        ):
            raise PublicationError(f"{name} capture SHA256 differs from inference report")
    tensor_digests = {name: _tensor_set_digest(value) for name, value in captures.items()}
    comparisons = product_report["comparisons"]
    output_digests = {item["implementation"]: item["output_sha256"] for item in comparisons}
    tensor_sets_identical = len(set(tensor_digests.values())) == 1
    mp4_outputs_identical = len(set(output_digests.values())) == 1
    return {
        "workload": workload_name,
        "variant": variant,
        "candidate_tensor_sha256_sets_identical": tensor_sets_identical,
        "candidate_tensor_set_sha256": (
            next(iter(tensor_digests.values())) if tensor_sets_identical else None
        ),
        "candidate_tensor_set_sha256_by_implementation": tensor_digests,
        "candidate_mp4_sha256_identical": mp4_outputs_identical,
        "candidate_mp4_sha256": (
            next(iter(output_digests.values())) if mp4_outputs_identical else None
        ),
        "candidate_mp4_sha256_by_implementation": output_digests,
        "capture_manifest_sha256": hashes,
        "run_manifest_sha256": {
            item["implementation"]: item["run_manifest_sha256"] for item in comparisons
        },
    }


def _compact_workload(
    source: EvidenceSource,
    base: str,
    workload_name: str,
    variant: str,
    metadata: dict[str, Any],
    workload: dict[str, Any],
    workload_sha: str,
    contract_record: dict[str, Any],
    matrix: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    workload_id = workload["id"]
    directory = source.root / f"{base}-{variant}"
    matrix_variant = matrix["variants"][variant]
    selection_path, selection = _verified_artifact(
        source, matrix_variant.get("selection"), label="Winner selection"
    )
    search_state_path, state = _verified_artifact(
        source, matrix_variant.get("search_state"), label="Search state"
    )
    search = selection.get("search", {})
    if (
        selection_path != directory / "selection.json"
        or search_state_path != directory / "search-state.json"
        or any(search.get(k) != matrix_variant["search_state"][k] for k in ("path", "sha256"))
    ):
        raise PublicationError("Winner selection refers to a different search state")
    campaign_path, campaign = _verified_artifact(
        source, matrix_variant.get("campaign"), label=f"{base}-{variant} campaign"
    )
    if set(campaign.get("implementations", {})) != set(ACTIVE_IMPLEMENTATIONS):
        raise PublicationError("New publications require trtvideo, vstrt, and tas participants")
    if selection.get("status") != "valid" or set(selection.get("winners", {})) != set(
        EXTERNAL_IMPLEMENTATIONS
    ):
        raise PublicationError(
            f"Selection does not contain valid TAS/vs-mlrt winners: {selection_path}"
        )
    if (
        campaign.get("status") != "valid"
        or campaign.get("publishable") is not True
        or campaign.get("execution_profile") != "tuned"
        or campaign.get("workload_id") != workload_id
        or campaign.get("variant") != variant
    ):
        raise PublicationError(f"Campaign is not publishable: {campaign_path}")
    try:
        expected_quality = winner_contract(campaign, workload)
    except ManifestContractError as exc:
        raise PublicationError(f"{exc}: {campaign_path}") from exc
    quality = {}
    for name in WINNER_QUALITY_TYPES:
        path, report = _verified_artifact(
            source, matrix_variant.get("quality", {}).get(name), label=name
        )
        try:
            validate_winner_quality(name, report, contract=expected_quality)
        except ManifestContractError as exc:
            raise PublicationError(f"{exc}: {path}") from exc
        quality[name] = report
    inference_report = quality["inference_parity"]
    preprocessing_report = quality["preprocessing_diagnostic"]
    product_report = quality["product_output"]
    matrix_environment = matrix.get("environment", {})
    campaign_environment = campaign["environment"]
    if matrix_environment.get("repository_revision") != campaign_environment.get(
        "repository_revision"
    ) or any(
        matrix_environment.get("gpu", {}).get(key) is None
        or matrix_environment["gpu"][key] != campaign_environment.get("gpu", {}).get(key)
        for key in ("name", "driver_version", "power_limit_w")
    ):
        raise PublicationError(f"Publication matrix session environment differs: {campaign_path}")
    contract = contract_record["contract"]
    expected_record = {
        "path": contract_record["path"],
        "sha256": contract_record["sha256"],
        "schema_version": contract["schema_version"],
    }
    if (
        any(
            record.get("workload_id") != workload_id or record.get("variant") != variant
            for record in (state, selection, campaign)
        )
        or state.get("workload_sha256") != workload_sha
        or state.get("contract") != expected_record
        or state.get("search_policy") != contract["search"]
        or state.get("selection_policy") != contract["selection"]
        or selection.get("selection_policy") != contract["selection"]
    ):
        raise PublicationError(
            f"Workload tuning contract does not match search evidence: {search_state_path}"
        )
    rounds = _campaign_rounds(
        source, campaign_path, campaign, workload, workload_sha, selection["winners"]
    )
    records = matrix_variant["quality"]
    try:
        validate_selection(
            selection, state, campaign, winners=matrix_variant.get("winners", {}), quality=records
        )
    except ManifestContractError as exc:
        raise PublicationError(f"{selection_path}: {exc}") from exc
    compact = {
        "workload_id": selection["workload_id"],
        "workload": workload_name,
        "variant": variant,
        "benchmark_contract_version": selection["benchmark_contract_version"],
        "status": "valid",
        "selection": {
            "path": source.canonical(selection_path),
            "sha256": matrix_variant["selection"]["sha256"],
            "policy": selection["selection_policy"],
            "search": {
                "state_path": source.canonical(search_state_path),
                "state_sha256": matrix_variant["search_state"]["sha256"],
                "completion": search["completion"],
                "resource_limits": search["resource_limits"],
                **(
                    {"cuda_graph_resource_limit": search["cuda_graph_resource_limit"]}
                    if "cuda_graph_resource_limit" in search
                    else {}
                ),
            },
            "winners": selection["winners"],
            "tas_preflight": _compact_tas_preflight(
                source,
                selection["tas_preflight"],
                directory=directory,
                first=rounds[0],
                winner=selection["winners"]["tas"]["candidate_id"],
            ),
            **{
                key: [
                    _compact_candidate(
                        source,
                        item,
                        directory=directory,
                        stage=stage,
                        campaign=campaign,
                        policy=contract["search"][stage],
                        output_size=benchmark_output_size(workload, variant),
                    )
                    for item in selection[key]
                ]
                for key, stage in (
                    ("reconnaissance", "reconnaissance"),
                    ("candidates", "confirmation"),
                )
            },
            "disqualifications": selection["disqualifications"],
        },
        "intra_session_reproducibility": _intra_session_reproducibility(selection, campaign),
        "final_campaign": {
            "execution_profile": campaign["execution_profile"],
            "participants": list(ACTIVE_IMPLEMENTATIONS),
            "workload_id": campaign["workload_id"],
            "variant": campaign["variant"],
            "benchmark_contract_version": campaign["benchmark_contract_version"],
            "status": campaign["status"],
            "publishable": campaign["publishable"],
            "campaign": {
                "path": source.canonical(campaign_path),
                "sha256": matrix_variant["campaign"]["sha256"],
            },
            "environment": campaign["environment"],
            "parameters": campaign["parameters"],
            "assets": campaign["assets"],
            "quality": {
                "inference_parity": _compact_inference(
                    inference_report,
                    records["inference_parity"],
                ),
                "preprocessing_diagnostic": _compact_preprocessing(
                    preprocessing_report,
                    records["preprocessing_diagnostic"],
                ),
                "product_output": _compact_product_output(
                    product_report, records["product_output"]
                ),
            },
            "results": [
                _compact_result(
                    rounds, campaign, name, campaign["implementations"][name], metadata[name]
                )
                for name in ACTIVE_IMPLEMENTATIONS
            ],
        },
    }
    identity = _output_identity(
        source, base, workload_name, variant, selection["winners"], product_report, inference_report
    )
    return compact, rounds[0]["trtvideo"], identity


def _implementation_metadata(path: Path) -> dict[str, Any]:
    source = read_json_object(path, error=PublicationError)["implementations"]
    return {
        "trtvideo": {"product": "trtvideo"},
        "vstrt": {
            key: value
            for key, value in source["vstrt"].items()
            if key in {"source", "source_revision", "version", "tensorrt_version"}
        }
        | {"product": "vs-mlrt"},
        "tas": {
            key: value
            for key, value in source["tas"].items()
            if key
            in {
                "source",
                "source_revision",
                "version",
                "upstream_image",
                "tensorrt_version",
                "exact_model_match",
                "exact_engine_match",
                "execution_profiles",
                "python_version",
                "torch_version",
                "nelux_version",
                "ffmpeg_version",
                "adapter",
                "adapter_sha256",
                "encoder_adapter",
                "engine_builder",
            }
        }
        | {"product": "TheAnimeScripter"},
    }


def build_document(
    source: EvidenceSource,
    implementations_path: Path,
    contract_root: Path = Path("."),
) -> dict[str, Any]:
    workload_specs = _workloads_for_source(source)
    metadata = _implementation_metadata(implementations_path)
    matrix = load_workflow_matrix(contract_root / "benchmarks/workflows/canonical.json")
    by_base = {Path(spec.manifest).stem: spec for spec in matrix.workloads}
    contracts: dict[str, Any] = {}
    workloads = []
    identities = []
    matrices = []
    first_run = None
    for base in dict.fromkeys(base for base, _, _ in workload_specs):
        if base not in by_base:
            raise PublicationError(f"Missing canonical tuning workload: {base}")
        spec = by_base[base]
        workload, workload_sha = read_json_snapshot(
            contract_root / spec.manifest, error=PublicationError
        )
        contract, contract_sha = read_json_snapshot(
            contract_root / spec.tuning_contract, error=PublicationError
        )
        record = {"path": spec.tuning_contract, "sha256": contract_sha, "contract": contract}
        contracts[workload["id"]] = record
        reference = str(CANONICAL_ROOT / f"{base}-matrix.json")
        path = source.resolve(reference)
        evidence, digest = read_json_snapshot(path, error=PublicationError)
        if evidence.get("status") != "valid" or evidence.get("publishable") is not True:
            raise PublicationError(f"Publication matrix is not publishable: {path}")
        matrices.append({"path": reference, "sha256": digest, "evidence": evidence})
        for item, name, variant in workload_specs:
            if item != base:
                continue
            result, run, identity = _compact_workload(
                source, base, name, variant, metadata, workload, workload_sha, record, evidence
            )
            if first_run is None:
                first_run = run
            workloads.append(result)
            identities.append(identity)
            _check_session_environment(
                result["final_campaign"]["environment"],
                workloads[0]["final_campaign"]["environment"],
                label=f"{workload['id']} {variant}",
            )
    assert first_run is not None
    environment = first_run["environment"]
    revision = environment["image"]["repository_revision"]
    date_utc = str(first_run["started_at_utc"])[:10]
    independent = {
        "capture_manifest_sha256_differ": all(
            len(set(item["capture_manifest_sha256"].values())) == 2 for item in identities
        ),
        "run_manifest_sha256_differ": all(
            len(set(item["run_manifest_sha256"].values())) == 2 for item in identities
        ),
        "container_image_id_differ": all(
            workload["final_campaign"]["results"][1]["image_id"]
            != workload["final_campaign"]["results"][2]["image_id"]
            for workload in workloads
        ),
        "engine_sha256_differ": all(
            workload["final_campaign"]["results"][1]["engine_sha256"]
            != workload["final_campaign"]["results"][2]["engine_sha256"]
            for workload in workloads
        ),
    }
    if not all(value for key, value in independent.items() if key != "engine_sha256_differ"):
        raise PublicationError("External provenance is not independent")

    return {
        "schema_version": 7,
        "document_type": "published_tuned_results",
        "status": "valid",
        "publishable": True,
        "scope": {
            "date_utc": date_utc,
            "measurement_revision": revision,
            "source_dirty": False,
            "execution_profile": "tuned",
            "participants": list(ACTIVE_IMPLEMENTATIONS),
            "claim_scope": (
                "Best validated throughput selected by the predeclared vs-mlrt stream "
                "search and TAS categorical I/O grid with independent confirmation, "
                "followed by independent quality gates and rotated winner campaigns."
            ),
        },
        "environment": {
            "hardware": {"cpu": environment["cpu"], "gpu": environment["gpu"]},
            "project_runtime": {
                "image": environment["image"],
                "software": environment["software"],
            },
            "implementations": metadata,
        },
        "methodology": {
            "measured_frames": 1000,
            "warmup_frames": {"realesrgan_x2plus": 30, "span": 100},
            "initial_rounds": 3,
            "extra_rounds_on_spread": 2,
            "idle_seconds": 10,
            "spread_threshold": 0.05,
            "stability_policy": "full-range-3-then-consensus-4-of-5",
            "selection_uses_separate_winner_campaign": True,
            "quality_gate_uses_selected_winners": True,
            "adaptive_search_by_workload": contracts,
        },
        "external_output_identity": {
            "status": "verified",
            "all_candidate_tensor_sets_identical": all(
                item["candidate_tensor_sha256_sets_identical"] for item in identities
            ),
            "all_candidate_mp4_outputs_identical": all(
                item["candidate_mp4_sha256_identical"] for item in identities
            ),
            "interpretation": _identity_interpretation(identities),
            "tensor_set_digest": (
                "SHA-256 of ordered stage<TAB>frame_index<TAB>artifact_sha256<LF> records"
            ),
            "independent_provenance": independent,
            "workloads": identities,
        },
        "publication_matrices": matrices,
        "workloads": workloads,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--implementations", type=Path, default=DEFAULT_IMPLEMENTATIONS)
    parser.add_argument(
        "--contract-root",
        type=Path,
        default=Path("."),
        help="Checkout containing the measured workflow matrix and tuning contracts",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    document = build_document(
        EvidenceSource(args.source_dir),
        args.implementations,
        args.contract_root,
    )
    write_atomic_text(args.output, json.dumps(document, indent=2, allow_nan=False) + "\n")
    print(f"Published tuned results: {args.output}")


if __name__ == "__main__":
    main()
