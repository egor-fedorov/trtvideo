"""Validate and summarize a frozen set of campaign rounds without reading files."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from benchmarks.scripts.campaign.core import IMPLEMENTATIONS
from benchmarks.scripts.contracts.manifest import ManifestContractError as CampaignError
from benchmarks.scripts.contracts.manifest import (
    RunExpectation,
    RunIdentity,
    benchmark_output_size,
    extract_run_identity,
    sdr_conversion,
    validate_execution_profile,
    validate_run_manifest,
)
from benchmarks.scripts.contracts.numbers import is_finite_number
from benchmarks.scripts.contracts.repeatability import verify_repeats
from benchmarks.scripts.runtime.lifecycle import median_detailed_phase_intervals
from benchmarks.scripts.runtime.suite import compute_suite_statistics
from benchmarks.scripts.workloads.manifest import WorkloadError, find_clip_variant
from trtvideo.benchmarking.lifecycle import LifecycleTimingError


@dataclass(frozen=True)
class StabilityAssessment:
    """Result of applying the campaign's two-phase stability policy."""

    status: str
    threshold: float
    full_relative_spread: float
    consensus_rounds: tuple[int, ...] = ()
    consensus_values_fps: tuple[float, ...] = ()
    consensus_relative_spread: float | None = None
    outlier_round: int | None = None
    outlier_fps: float | None = None

    def as_dict(self) -> dict[str, Any]:
        consensus = None
        if self.consensus_rounds:
            consensus = {
                "required_rounds": 4,
                "rounds": list(self.consensus_rounds),
                "values_fps": list(self.consensus_values_fps),
                "relative_spread": self.consensus_relative_spread,
                "accepted": self.consensus_relative_spread is not None
                and self.consensus_relative_spread <= self.threshold,
            }
        outlier = None
        if self.outlier_round is not None:
            outlier = {
                "round": self.outlier_round,
                "fps": self.outlier_fps,
            }
        return {
            "status": self.status,
            "policy": "full-range-3-then-consensus-4-of-5",
            "threshold": self.threshold,
            "full_relative_spread": self.full_relative_spread,
            "consensus": consensus,
            "outlier": outlier,
        }


def _metric(manifest: dict[str, Any], *keys: str) -> float:
    value: Any = manifest.get("measured", {}).get("metrics", {})
    for key in keys:
        if not isinstance(value, dict):
            break
        value = value.get(key)
    if not is_finite_number(value):
        raise CampaignError(f"Manifest has no numeric measured metric: {'.'.join(keys)}")
    return float(value)


def _output_value(manifest: dict[str, Any], *keys: str) -> float:
    value: Any = manifest.get("measured", {})
    for key in keys:
        if not isinstance(value, dict):
            break
        value = value.get(key)
    if not is_finite_number(value):
        raise CampaignError(f"Manifest has no numeric output value: {'.'.join(keys)}")
    return float(value)


def _cpu_contract(manifest: dict[str, Any]) -> dict[str, Any]:
    value = manifest.get("measured", {}).get("metrics", {}).get("cpu")
    if not isinstance(value, dict):
        raise CampaignError("Manifest has no measured CPU accounting")
    contract = {
        "accounting": value.get("accounting"),
        "scope": value.get("scope"),
        "available_logical_cpus": value.get("available_logical_cpus"),
    }
    if not isinstance(contract["accounting"], str) or not contract["accounting"]:
        raise CampaignError("Manifest has no CPU accounting method")
    if not isinstance(contract["scope"], str) or not contract["scope"]:
        raise CampaignError("Manifest has no CPU accounting scope")
    if (
        not isinstance(contract["available_logical_cpus"], int)
        or contract["available_logical_cpus"] <= 0
    ):
        raise CampaignError("Manifest has an invalid available logical CPU count")
    return contract


def _lifecycle_contract(manifest: dict[str, Any]) -> dict[str, str]:
    value = manifest.get("measured", {}).get("metrics", {}).get("lifecycle")
    if not isinstance(value, dict):
        raise CampaignError("Manifest has no lifecycle timing scopes")
    clock = value.get("clock")
    boundary_contract = value.get("boundary_contract")
    if (
        not isinstance(clock, str)
        or not clock
        or not isinstance(boundary_contract, str)
        or not boundary_contract
    ):
        raise CampaignError("Manifest has an invalid lifecycle timing contract")
    wall_time_sec = _metric(manifest, "wall_time_sec")
    total_sec = _metric(manifest, "lifecycle", "total_sec")
    if abs(total_sec - wall_time_sec) > 0.001:
        raise CampaignError("Lifecycle scopes do not cover measured wall time")
    scope_total = sum(
        _metric(manifest, "lifecycle", key)
        for key in (
            "startup_sec",
            "steady_state_frame_loop_sec",
            "finalize_mux_sec",
        )
    )
    if abs(scope_total - total_sec) > 0.001:
        raise CampaignError("Lifecycle scope durations do not sum to total time")
    return {
        "clock": clock,
        "boundary_contract": boundary_contract,
    }


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def _relative_spread(values: list[float]) -> float:
    median = _median(values)
    if median <= 0:
        raise CampaignError("FPS values must have a positive median")
    return (max(values) - min(values)) / median


def _assess_stability(
    values: list[float],
    *,
    threshold: float,
) -> StabilityAssessment:
    """Apply the canonical three-run, then four-of-five consensus policy."""
    if len(values) not in {3, 5}:
        raise CampaignError(f"Stability assessment requires 3 or 5 values, got {len(values)}")

    full_spread = _relative_spread(values)
    if full_spread <= threshold:
        return StabilityAssessment(
            status="stable",
            threshold=threshold,
            full_relative_spread=full_spread,
        )
    if len(values) == 3:
        return StabilityAssessment(
            status="needs-extra-runs",
            threshold=threshold,
            full_relative_spread=full_spread,
        )

    indexed_values = tuple(enumerate(values, start=1))
    candidates = []
    for candidate in combinations(indexed_values, 4):
        candidate_values = [value for _, value in candidate]
        candidates.append((_relative_spread(candidate_values), candidate))
    consensus_spread, consensus = min(
        candidates,
        key=lambda item: (item[0], tuple(index for index, _ in item[1])),
    )
    consensus_rounds = tuple(index for index, _ in consensus)
    consensus_values = tuple(value for _, value in consensus)
    excluded = next(item for item in indexed_values if item not in consensus)
    status = "stable-with-one-outlier" if consensus_spread <= threshold else "unstable"
    return StabilityAssessment(
        status=status,
        threshold=threshold,
        full_relative_spread=full_spread,
        consensus_rounds=consensus_rounds,
        consensus_values_fps=consensus_values,
        consensus_relative_spread=consensus_spread,
        outlier_round=excluded[0] if status == "stable-with-one-outlier" else None,
        outlier_fps=excluded[1] if status == "stable-with-one-outlier" else None,
    )


def _validate_manifest(
    manifest: dict[str, Any],
    *,
    implementation: str,
    round_index: int,
    output_size: tuple[int, int],
) -> RunIdentity:
    try:
        return validate_run_manifest(
            manifest,
            expectation=RunExpectation(
                product=IMPLEMENTATIONS[implementation],
                run_index=1,
                canonical_output_size=output_size,
            ),
        )
    except CampaignError as exc:
        raise CampaignError(f"{implementation} round {round_index}: {exc}") from exc


def _validate_common_contract(
    rounds: list[dict[str, dict[str, Any]]],
    *,
    workload: dict[str, Any],
    idle_seconds: float,
    execution_profile: str,
) -> dict[str, Any]:
    first = rounds[0]["trtvideo"]
    first_identity = extract_run_identity(first)
    workload_id = first_identity.workload_id
    variant = first_identity.variant
    output_size = benchmark_output_size(workload, variant)
    revision = first_identity.repository_revision
    encoder = first_identity.encoder
    input_sha = first_identity.input_sha256
    onnx_sha = first_identity.onnx_sha256
    gpu = first.get("environment", {}).get("gpu")
    cpu = first.get("environment", {}).get("cpu")
    frames = first_identity.frames
    warmup_frames = first_identity.warmup_frames
    contract_version = first_identity.benchmark_contract_version
    cpu_contract = _cpu_contract(first)
    lifecycle_contract = _lifecycle_contract(first)
    conversion = sdr_conversion(first)
    image_ids: dict[str, str] = {}
    engine_hashes: dict[str, str] = {}
    execution_profiles: dict[str, dict[str, Any]] = {}
    for round_index, round_data in enumerate(rounds, start=1):
        for implementation, manifest in round_data.items():
            identity = _validate_manifest(
                manifest,
                implementation=implementation,
                round_index=round_index,
                output_size=output_size,
            )
            if implementation == "trtvideo" and sdr_conversion(manifest) != conversion:
                raise CampaignError(f"trtvideo round {round_index} changed SDR conversion")
            environment = manifest.get("environment", {})
            checks = {
                "workload": (identity.workload_id, workload_id),
                "variant": (identity.variant, variant),
                "repository revision": (
                    identity.repository_revision,
                    revision,
                ),
                "GPU": (environment.get("gpu"), gpu),
                "CPU": (environment.get("cpu"), cpu),
                "CPU accounting": (_cpu_contract(manifest), cpu_contract),
                "lifecycle timing": (
                    _lifecycle_contract(manifest),
                    lifecycle_contract,
                ),
                "frame count": (identity.frames, frames),
                "warmup frame count": (identity.warmup_frames, warmup_frames),
                "benchmark contract version": (
                    identity.benchmark_contract_version,
                    contract_version,
                ),
                "encoder contract": (identity.encoder, encoder),
                "input SHA256": (identity.input_sha256, input_sha),
                "ONNX SHA256": (identity.onnx_sha256, onnx_sha),
                "workload manifest SHA256": (
                    identity.workload_sha256,
                    first_identity.workload_sha256,
                ),
            }
            for label, (actual, expected) in checks.items():
                if actual != expected:
                    raise CampaignError(f"{implementation} round {round_index} changed {label}")
            image_id = identity.image_id
            previous_image = image_ids.setdefault(implementation, image_id)
            if image_id != previous_image:
                raise CampaignError(f"{implementation} image changed between rounds")
            engine_hash = identity.engine_sha256
            previous_engine = engine_hashes.setdefault(implementation, engine_hash)
            if engine_hash != previous_engine:
                raise CampaignError(f"{implementation} engine changed between rounds")
            if implementation in {"vstrt", "tas"}:
                profile = validate_execution_profile(
                    manifest,
                    implementation=implementation,
                    expected_profile=execution_profile,
                )
                previous_profile = execution_profiles.setdefault(
                    implementation,
                    profile,
                )
                if profile != previous_profile:
                    raise CampaignError(
                        f"{implementation} execution profile changed between rounds"
                    )

    if engine_hashes["trtvideo"] != engine_hashes["vstrt"]:
        raise CampaignError("trtvideo and vstrt must use the same serialized engine")

    benchmark = workload.get("benchmark", {})
    canonical_checks = {
        "contract version": (
            contract_version,
            benchmark.get("contract_version"),
        ),
        "measured frames": (frames, benchmark.get("measured_frames")),
        "warmup frames": (warmup_frames, benchmark.get("warmup_frames")),
        "idle seconds": (idle_seconds, benchmark.get("idle_seconds")),
        "initial rounds": (3, benchmark.get("initial_runs")),
        "extra rounds": (2, benchmark.get("extra_runs_on_spread")),
    }
    try:
        clip = find_clip_variant(workload, variant)
        output = clip["benchmark_output"]
        canonical_checks["bitrate"] = (
            encoder.get("target_bitrate_bps"),
            output["bitrate_mbps"] * 1_000_000,
        )
        shapes = {
            "input": [3, clip["height"], clip["width"]],
            "output": [3, output["height"], output["width"]],
        }
    except (WorkloadError, KeyError, TypeError) as exc:
        raise CampaignError(f"Invalid workload variant: {exc}") from exc
    for label, (actual, expected) in canonical_checks.items():
        if actual != expected:
            raise CampaignError(f"Campaign {label} is not canonical ({actual!r} != {expected!r})")
    return {
        "workload_id": workload_id,
        "variant": variant,
        "repository_revision": revision,
        "input_sha256": input_sha,
        "onnx_sha256": onnx_sha,
        "encoder": encoder,
        "gpu": gpu,
        "cpu": cpu,
        "frames": frames,
        "warmup_frames": warmup_frames,
        "benchmark_contract_version": contract_version,
        "product_output_frames": workload.get("clip", {}).get("frames"),
        "tensor_shapes": shapes,
        "model_space_thresholds": workload.get("quality", {})
        .get("model_space", {})
        .get("inference", {})
        .get("output_thresholds"),
        "model_space_frame_indices": workload.get("quality", {})
        .get("model_space", {})
        .get("frame_indices"),
        "model_space_contract_version": workload.get("quality", {})
        .get("model_space", {})
        .get("contract_version"),
        "product_output_frame_indices": workload.get("quality", {})
        .get("product_output", {})
        .get("frame_indices"),
        "product_output_thresholds": workload.get("quality", {})
        .get("product_output", {})
        .get("thresholds"),
        "product_output_crop_names": [
            crop.get("name")
            for crop in workload.get("quality", {}).get("product_output", {}).get("crops", [])
            if isinstance(crop, dict)
        ],
        "cpu_accounting": cpu_contract,
        "lifecycle_timing": lifecycle_contract,
        "sdr_conversion": conversion,
        "image_ids": image_ids,
        "engine_hashes": engine_hashes,
        "execution_profile": execution_profile,
        "execution_profiles": execution_profiles,
    }


def _implementation_statistics(
    rounds: list[dict[str, dict[str, Any]]], implementation: str
) -> dict[str, Any]:
    manifests = [round_data[implementation] for round_data in rounds]
    fps = [
        manifest["parameters"]["frames"] / _metric(manifest, "wall_time_sec")
        for manifest in manifests
    ]
    statistics_report = compute_suite_statistics(fps)
    try:
        lifecycle_intervals = median_detailed_phase_intervals(
            manifest["measured"]["metrics"]["lifecycle"] for manifest in manifests
        )
    except LifecycleTimingError as exc:
        raise CampaignError(f"{implementation}: {exc}") from exc
    statistics_report.update(
        {
            "median_wall_time_sec": _median(
                [_metric(manifest, "wall_time_sec") for manifest in manifests]
            ),
            "median_cpu_cores": _median(
                [_metric(manifest, "cpu", "average_cores") for manifest in manifests]
            ),
            "median_cpu_capacity_percent": _median(
                [_metric(manifest, "cpu", "capacity_percent") for manifest in manifests]
            ),
            "median_startup_sec": _median(
                [_metric(manifest, "lifecycle", "startup_sec") for manifest in manifests]
            ),
            "median_steady_state_frame_loop_sec": _median(
                [
                    _metric(
                        manifest,
                        "lifecycle",
                        "steady_state_frame_loop_sec",
                    )
                    for manifest in manifests
                ]
            ),
            "median_finalize_mux_sec": _median(
                [_metric(manifest, "lifecycle", "finalize_mux_sec") for manifest in manifests]
            ),
            "median_lifecycle_intervals_sec": lifecycle_intervals,
            "median_gpu_utilization_percent": _median(
                [
                    _metric(manifest, "nvml", "utilization", "average_gpu_percent")
                    for manifest in manifests
                ]
            ),
            "median_power_w": _median(
                [_metric(manifest, "nvml", "power", "average_w") for manifest in manifests]
            ),
            "median_joules_per_frame": _median(
                [_metric(manifest, "nvml", "power", "joules_per_frame") for manifest in manifests]
            ),
            "median_peak_vram_mib": _median(
                [_metric(manifest, "nvml", "memory", "peak_delta_mib") for manifest in manifests]
            ),
            "median_output_bitrate_mbps": _median(
                [
                    _output_value(
                        manifest,
                        "validation",
                        "observed",
                        "video_bitrate_bps",
                    )
                    / 1_000_000
                    for manifest in manifests
                ]
            ),
            "median_output_size_mib": _median(
                [
                    _output_value(manifest, "output", "size_bytes") / (1024 * 1024)
                    for manifest in manifests
                ]
            ),
        }
    )
    return statistics_report


def summarize_rounds(
    rounds: list[dict[str, dict[str, Any]]],
    *,
    workload: dict[str, Any],
    idle_seconds: float,
    execution_profile: str,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Apply the same run checks, stability policy and medians at aggregation and export."""
    if len(rounds) not in {3, 5} or any(set(row) != set(IMPLEMENTATIONS) for row in rounds):
        raise CampaignError("Campaign requires 3 or 5 complete rounds")
    contract = _validate_common_contract(
        rounds, workload=workload, idle_seconds=idle_seconds, execution_profile=execution_profile
    )
    implementation_results: dict[str, Any] = {}
    spread_threshold = float(workload["benchmark"]["spread_threshold"])
    for name, product in IMPLEMENTATIONS.items():
        statistics_report = _implementation_statistics(rounds, name)
        stability = _assess_stability(
            statistics_report["values_fps"],
            threshold=spread_threshold,
        )
        implementation_results[name] = {
            "product": product,
            "luma_murmur3_sequence_sha256": verify_repeats(
                [row[name] for row in rounds], label=f"{name} campaign"
            ),
            "image_id": contract["image_ids"][name],
            "engine_sha256": contract["engine_hashes"][name],
            "statistics": statistics_report,
            "stability": stability.as_dict(),
        }

    trtvideo_fps = implementation_results["trtvideo"]["statistics"]["median_fps"]
    for result in implementation_results.values():
        median_fps = result["statistics"]["median_fps"]
        result["relative_to_trtvideo_percent"] = (median_fps / trtvideo_fps - 1) * 100

    unstable = [
        name
        for name, result in implementation_results.items()
        if result["stability"]["status"] in {"needs-extra-runs", "unstable"}
    ]
    stable_with_outlier = [
        name
        for name, result in implementation_results.items()
        if result["stability"]["status"] == "stable-with-one-outlier"
    ]
    needs_extra = len(rounds) == 3 and bool(unstable)
    status = "needs-extra-runs" if needs_extra else ("unstable" if unstable else "valid")
    publication_warnings = []
    for name in stable_with_outlier:
        result = implementation_results[name]
        stability = result["stability"]
        outlier = stability["outlier"]
        consensus = stability["consensus"]
        publication_warnings.append(
            f"{result['product']} is stable with one outlier: "
            f"round {outlier['round']} at {outlier['fps']:.3f} FPS; "
            f"full spread {stability['full_relative_spread']:.2%}, "
            f"4-of-5 consensus spread {consensus['relative_spread']:.2%}"
        )
    return (
        contract,
        {
            "status": status,
            "workload_id": contract["workload_id"],
            "benchmark_contract_version": contract["benchmark_contract_version"],
            "variant": contract["variant"],
            "parameters": {
                "rounds": len(rounds),
                "warmup_frames": contract["warmup_frames"],
                "measured_frames": contract["frames"],
                "idle_seconds": idle_seconds,
                "spread_threshold": spread_threshold,
                "stability_policy": "full-range-3-then-consensus-4-of-5",
                "encoder": contract["encoder"],
                "cpu_accounting": contract["cpu_accounting"],
                "execution_profiles": contract["execution_profiles"],
                "sdr_conversion": contract["sdr_conversion"],
                "tensor_quality_contract_version": contract["model_space_contract_version"],
            },
            "environment": {
                "repository_revision": contract["repository_revision"],
                "gpu": contract["gpu"],
                "cpu": contract["cpu"],
            },
            "assets": {
                "input_sha256": contract["input_sha256"],
                "onnx_sha256": contract["onnx_sha256"],
            },
            "unstable_implementations": unstable,
            "stable_with_outlier_implementations": stable_with_outlier,
            "needs_extra_runs": needs_extra,
            "implementations": implementation_results,
        },
        publication_warnings,
    )
