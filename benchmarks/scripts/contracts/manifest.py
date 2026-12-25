"""Canonical loading and identity checks for benchmark run manifests."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.scripts.contracts.benchmark import (
    BITRATE_TOLERANCE,
    VIDEO_FORMAT,
    CompetitorError,
    output_gop,
    video_timing_errors,
)
from benchmarks.scripts.contracts.numbers import is_finite_number, is_integer
from benchmarks.scripts.contracts.tas import validate_recorded_tas
from benchmarks.scripts.runtime.io import read_json_object
from benchmarks.scripts.runtime.nvml import sensor_error, valid_measured_sampling
from benchmarks.scripts.workloads.manifest import WorkloadError, find_clip_variant

PROFILE_PARAMETER_KEYS = (
    "execution_profile",
    "vspipe_requests",
    "num_streams",
    "vapoursynth_threads",
    "cuda_graph",
)
TAS_PROFILE_PARAMETER_KEYS = (
    "execution_profile",
    "decode_method",
    "writer",
    "cuda_graph",
)


class ManifestContractError(RuntimeError):
    """Raised when benchmark evidence violates the shared manifest contract."""


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object from benchmark evidence."""
    return read_json_object(path, error=ManifestContractError)


def artifact_path(root: Path, value: Any, *, label: str) -> Path:
    """Resolve a repository-relative artifact without allowing path escape."""
    if not isinstance(value, str) or not value:
        raise ManifestContractError(f"{label} has no artifact path")
    path = (root / value).resolve()
    if path != root and root not in path.parents:
        raise ManifestContractError(f"{label} escapes the repository root")
    return path


def clean_build_flag(value: object) -> bool:
    """Raw build metadata uses the literal 0 (environment string or integer), not truthiness."""
    return value == "0" or (type(value) is int and value == 0)


def asset_sha(
    manifest: dict[str, Any],
    name: str,
    *,
    exact_length: int | None = None,
) -> str:
    """Extract one required asset checksum."""
    value = manifest.get("assets", {}).get(name, {}).get("sha256")
    if not isinstance(value, str) or not value:
        raise ManifestContractError(f"Manifest has no SHA256 for {name}")
    if exact_length is not None and len(value) != exact_length:
        raise ManifestContractError(
            f"Manifest {name} SHA256 must contain {exact_length} characters"
        )
    return value


def benchmark_contract_version(manifest: dict[str, Any]) -> int:
    """Extract a positive workload benchmark contract version."""
    value = manifest.get("benchmark_contract_version")
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ManifestContractError("Manifest has no valid benchmark contract version")
    return value


def execution_profile(parameters: dict[str, Any]) -> dict[str, Any]:
    """Extract the scheduling or I/O profile without mixing implementation families."""
    tas = "decode_method" in parameters or "writer" in parameters
    if tas and any(
        key in parameters for key in ("vspipe_requests", "num_streams", "vapoursynth_threads")
    ):
        raise ManifestContractError("Manifest mixes TAS and VapourSynth execution profile fields")
    keys = TAS_PROFILE_PARAMETER_KEYS if tas else PROFILE_PARAMETER_KEYS
    missing = [key for key in keys if key not in parameters]
    if missing:
        raise ManifestContractError(
            "Manifest has no execution profile fields: " + ", ".join(missing)
        )
    profile = {key: parameters[key] for key in keys}
    if tas:
        if profile["decode_method"] not in ("cpu", "nvdec"):
            raise ManifestContractError("TAS decode_method must be cpu or nvdec")
        if profile["writer"] not in ("ffmpeg", "nelux"):
            raise ManifestContractError("TAS writer must be ffmpeg or nelux")
        if profile["cuda_graph"] is not True:
            raise ManifestContractError("TAS requires cuda_graph=true")
    return profile


def validate_execution_profile(
    manifest: dict[str, Any],
    *,
    implementation: str,
    expected_profile: str,
    expected_values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate scheduling fields against the requested execution profile."""
    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict):
        raise ManifestContractError("Manifest has no parameters")
    profile = execution_profile(parameters)
    if implementation in {"tas", "TheAnimeScripter"} and "decode_method" not in profile:
        raise ManifestContractError("TAS requires a TAS execution profile")
    if implementation in {"vstrt", "vs-mlrt"} and "decode_method" in profile:
        raise ManifestContractError("vs-mlrt requires a VapourSynth execution profile")
    if profile["execution_profile"] != expected_profile:
        raise ManifestContractError(
            f"{implementation} execution profile is "
            f"{profile['execution_profile']!r}, "
            f"expected {expected_profile!r}"
        )
    if expected_values is not None and profile != expected_values:
        raise ManifestContractError(f"{implementation} changed execution profile")
    return profile


def hardware_environment(
    environment: dict[str, Any], *, required: bool = True
) -> dict[str, Any] | None:
    """Extract the shared CPU/GPU session contract, excluding image/software metadata."""
    gpu = environment.get("gpu")
    cpu = environment.get("cpu")
    if required:
        if not isinstance(gpu, dict) or not gpu:
            raise ManifestContractError("Run manifest has no GPU contract")
        if not isinstance(cpu, dict) or not cpu:
            raise ManifestContractError("Run manifest has no CPU contract")
    if not isinstance(gpu, dict) or not isinstance(cpu, dict):
        return None
    return {"gpu": dict(gpu), "cpu": dict(cpu)}


@dataclass(frozen=True)
class RunIdentity:
    """Immutable identity shared by campaign and tuning validation."""

    workload_id: str
    variant: str
    benchmark_contract_version: int
    input_sha256: str
    onnx_sha256: str
    engine_sha256: str
    workload_sha256: str | None
    image_id: str
    repository_revision: str
    environment: dict[str, Any] | None
    frames: int
    warmup_frames: int | None
    encoder: dict[str, Any]
    tas_runtime: str | None = None

    def shared_model_key(self) -> tuple[Any, ...]:
        """Return fields that every implementation must share."""
        return (
            self.workload_id,
            self.variant,
            self.benchmark_contract_version,
            self.input_sha256,
            self.onnx_sha256,
            self.workload_sha256,
            self.repository_revision,
            json.dumps(self.environment, sort_keys=True),
            self.frames,
            self.warmup_frames,
            json.dumps(self.encoder, sort_keys=True),
        )

    def implementation_key(self) -> tuple[Any, ...]:
        """Return shared fields plus implementation-specific engine/image."""
        return (*self.shared_model_key(), self.engine_sha256, self.image_id, self.tas_runtime)

    def tuning_session_key(self) -> tuple[Any, ...]:
        """Return cross-stage fields that must not change during tuning."""
        return (
            self.workload_id,
            self.variant,
            self.benchmark_contract_version,
            self.input_sha256,
            self.onnx_sha256,
            self.workload_sha256,
            self.repository_revision,
            json.dumps(self.environment, sort_keys=True),
            json.dumps(self.encoder, sort_keys=True),
        )

    def tuning_implementation_key(self) -> tuple[Any, ...]:
        """Return the tuning session plus implementation image and engine."""
        return (*self.tuning_session_key(), self.engine_sha256, self.image_id, self.tas_runtime)

    def as_dict(self) -> dict[str, Any]:
        return {
            "workload_id": self.workload_id,
            "variant": self.variant,
            "benchmark_contract_version": self.benchmark_contract_version,
            "input_sha256": self.input_sha256,
            "onnx_sha256": self.onnx_sha256,
            "engine_sha256": self.engine_sha256,
            "workload_sha256": self.workload_sha256,
            "image_id": self.image_id,
            "repository_revision": self.repository_revision,
            "environment": self.environment,
            "frames": self.frames,
            "warmup_frames": self.warmup_frames,
            "encoder": self.encoder,
        }


@dataclass(frozen=True)
class RunExpectation:
    """Optional values required from a run in a specific validation context."""

    product: str | None = None
    workload_id: str | None = None
    variant: str | None = None
    benchmark_contract_version: int | None = None
    run_index: int | None = None
    implementation: str | None = None
    execution_profile: dict[str, Any] | None = None
    require_reproducible: bool = True
    require_media_validation: bool = False
    video_policy: VideoPolicy | None = None
    require_workload_identity: bool = True
    require_warmup_frames: bool = True
    require_hardware_environment: bool = False


def extract_run_identity(
    manifest: dict[str, Any],
    *,
    checksum_length: int | None = None,
    require_workload_identity: bool = True,
    require_warmup_frames: bool = True,
    require_hardware_environment: bool = False,
) -> RunIdentity:
    """Extract and structurally validate immutable run fields."""
    parameters = manifest.get("parameters")
    environment = manifest.get("environment")
    if not isinstance(environment, dict):
        raise ManifestContractError("Run manifest has no environment contract")
    image = environment.get("image")
    if not isinstance(parameters, dict):
        raise ManifestContractError("Run manifest has no parameters")
    if not isinstance(image, dict):
        raise ManifestContractError("Run manifest has no image identity")
    hardware = hardware_environment(environment, required=require_hardware_environment)
    encoder = parameters.get("encoder")
    if not isinstance(encoder, dict):
        raise ManifestContractError("Run manifest has no encoder contract")
    workload_id = manifest.get("workload_id")
    variant = manifest.get("variant")
    image_id = image.get("id")
    revision = image.get("repository_revision")
    frames = parameters.get("frames")
    warmup_frames = parameters.get("warmup_frames")
    if not isinstance(workload_id, str) or not workload_id:
        raise ManifestContractError("Run manifest has no workload id")
    if not isinstance(variant, str) or not variant:
        raise ManifestContractError("Run manifest has no variant")
    if not isinstance(image_id, str) or not image_id:
        raise ManifestContractError("Run manifest has no image id")
    if not isinstance(revision, str) or not revision:
        raise ManifestContractError("Run manifest has no repository revision")
    if not clean_build_flag(image.get("source_dirty")):
        raise ManifestContractError("Run manifest was built from dirty source")
    if not isinstance(frames, int) or isinstance(frames, bool) or frames <= 0:
        raise ManifestContractError("Run manifest has invalid measured frame count")
    if require_warmup_frames:
        if (
            not isinstance(warmup_frames, int)
            or isinstance(warmup_frames, bool)
            or warmup_frames <= 0
        ):
            raise ManifestContractError("Run manifest has invalid warmup frame count")
    elif warmup_frames is not None and (
        not isinstance(warmup_frames, int) or isinstance(warmup_frames, bool) or warmup_frames < 0
    ):
        raise ManifestContractError("Run manifest has invalid warmup frame count")
    workload_sha256 = (
        asset_sha(
            manifest,
            "workload_manifest",
            exact_length=checksum_length,
        )
        if require_workload_identity
        else None
    )
    return RunIdentity(
        workload_id=workload_id,
        variant=variant,
        benchmark_contract_version=benchmark_contract_version(manifest),
        input_sha256=asset_sha(
            manifest,
            "input",
            exact_length=checksum_length,
        ),
        onnx_sha256=asset_sha(
            manifest,
            "onnx",
            exact_length=checksum_length,
        ),
        engine_sha256=asset_sha(
            manifest,
            "engine",
            exact_length=checksum_length,
        ),
        workload_sha256=workload_sha256,
        image_id=image_id,
        repository_revision=revision,
        environment=hardware,
        frames=frames,
        warmup_frames=warmup_frames,
        encoder=encoder,
        tas_runtime=_tas_runtime_key(manifest),
    )


def sdr_conversion(manifest: dict[str, Any]) -> dict[str, str | None]:
    """Read the selected trtvideo conversion, never infer it from the input tags."""
    lifecycle = manifest.get("measured", {}).get("metrics", {}).get("lifecycle")
    return validate_sdr_conversion(
        lifecycle.get("sdr_conversion") if isinstance(lifecycle, dict) else None
    )


def validate_sdr_conversion(value: object) -> dict[str, str | None]:
    if not isinstance(value, dict) or set(value) != {"backend", "fallback_reason", "nvrtc_version"}:
        raise ManifestContractError("Missing or incomplete SDR conversion evidence")
    version = value["nvrtc_version"]
    reason = value["fallback_reason"]
    compiled = isinstance(version, str) and re.fullmatch(r"[0-9]+\.[0-9]+", version) is not None
    if value["backend"] == "fused-bt709-fp32" and compiled and reason is None:
        return value
    if value["backend"] == "cvcuda":
        if version is None and reason in (
            "disabled",
            "full-range",
            "other-matrix",
            "incompatible-layout-or-dtype",
            "nvrtc-unavailable",
        ):
            return value
        if compiled and reason in ("unsupported-target", "no-binary-for-gpu"):
            return value
    raise ManifestContractError("Invalid SDR conversion evidence")


@dataclass(frozen=True)
class VideoPolicy:
    width: int
    height: int
    fps: str
    interval_ms: int

    @classmethod
    def from_workload(cls, workload: dict[str, Any], variant: str) -> VideoPolicy:
        try:
            output = find_clip_variant(workload, variant)["benchmark_output"]
            return cls(
                output["width"],
                output["height"],
                workload["clip"]["fps"],
                workload["benchmark"]["nvml_sample_interval_ms"],
            )
        except (WorkloadError, KeyError, TypeError) as exc:
            raise ManifestContractError(f"Invalid workload output: {exc}") from exc


def _validate_video_stage(
    stage: Any, *, name: str, frames: int, bitrate_bps: int | None, video_policy: VideoPolicy
) -> dict[str, Any]:
    if (
        not isinstance(stage, dict)
        or not is_integer(stage.get("returncode"))
        or stage["returncode"] != 0
        or stage.get("timeout_seconds") is not None
    ):
        raise ManifestContractError(f"{name} process did not complete successfully")
    validation = stage.get("validation")
    if (
        not isinstance(validation, dict)
        or validation.get("valid") is not True
        or validation.get("errors") != []
    ):
        raise ManifestContractError(f"{name} failed complete media validation")
    checks = validation.get("checks")
    observed = validation.get("observed")
    if (
        not isinstance(checks, dict)
        or not all(v is True for v in checks.values())
        or not {
            "full_decode",
            "frame_count",
            "packet_count",
            "video_stream_count",
            "other_stream_count",
            "first_packet_keyframe",
            "pts_monotonic",
            "dts_monotonic",
            "fps",
            "duration",
            "keyframe_interval",
        }
        <= checks.keys()
        or not isinstance(observed, dict)
        or any(
            not is_integer(observed.get(key)) or observed[key] != frames
            for key in ("frame_count", "packet_count")
        )
    ):
        raise ManifestContractError(f"{name} media checks or frame count changed")
    for key, tag in VIDEO_FORMAT.items():
        if (
            checks.get(key) is not True
            or observed.get(key) != tag
            or (key == "has_b_frames" and not is_integer(observed[key]))
        ):
            raise ManifestContractError(f"{name} output {key} differs from the video contract")
    timing = video_timing_errors(
        observed, frames=frames, fps=video_policy.fps, gop_frames=output_gop(video_policy.fps)
    )
    if timing:
        raise ManifestContractError(f"{name} media timing differs from workload: {timing}")
    for key, expected in (("width", video_policy.width), ("height", video_policy.height)):
        if (
            checks.get(key) is not True
            or not is_integer(observed.get(key))
            or observed[key] != expected
        ):
            raise ManifestContractError(f"{name} output {key} differs from the workload")
    if bitrate_bps is not None:
        rate = observed.get("video_bitrate_bps")
        if (
            checks.get("bitrate") is not True
            or not is_finite_number(rate)
            or abs(rate - bitrate_bps) > bitrate_bps * BITRATE_TOLERANCE
        ):
            raise ManifestContractError(f"{name} bitrate outside the encoder contract")
    return stage


def _validate_resources(metrics: dict[str, Any]) -> None:
    cpu = metrics.get("cpu")
    if not isinstance(cpu, dict):
        raise ManifestContractError("Missing CPU accounting")
    available = cpu.get("available_logical_cpus")
    if not is_integer(available) or available <= 0:
        raise ManifestContractError("Invalid CPU count")
    nvml = metrics["nvml"]
    power = nvml.get("power")
    for group, field, maximum in (
        (cpu, "user_time_sec", None),
        (cpu, "system_time_sec", None),
        (cpu, "total_time_sec", None),
        (cpu, "average_cores", available),
        (cpu, "capacity_percent", 100),
        (nvml.get("utilization"), "average_gpu_percent", 100),
        (power, "average_w", None),
        (power, "energy_j", None),
        (power, "joules_per_frame", None),
        (nvml.get("memory"), "baseline_used_mib", None),
        (nvml.get("memory"), "peak_used_mib", None),
        (nvml.get("memory"), "peak_delta_mib", None),
    ):
        value = group.get(field) if isinstance(group, dict) else None
        if (
            not is_finite_number(value)
            or value < 0
            or (maximum is not None and value > maximum and not math.isclose(value, maximum))
        ):
            raise ManifestContractError(f"Invalid measured resource: {field}")
    wall = metrics["wall_time_sec"]
    total = cpu["user_time_sec"] + cpu["system_time_sec"]
    memory = nvml["memory"]
    for record, field, expected in (
        (memory, "peak_delta_mib", max(0, memory["peak_used_mib"] - memory["baseline_used_mib"])),
        (cpu, "total_time_sec", total),
        (cpu, "average_cores", total / wall),
        (cpu, "capacity_percent", total / wall / available * 100),
        (power, "average_w", power["energy_j"] / wall),
        (power, "joules_per_frame", power["energy_j"] / metrics["processed_frames"]),
    ):
        if not math.isclose(record[field], expected, rel_tol=1e-9, abs_tol=1e-9):
            raise ManifestContractError(f"Inconsistent measured resource: {field}")


def validate_video_measurement(
    manifest: dict[str, Any], *, bitrate_validation: bool, video_policy: VideoPolicy
) -> float:
    """Recheck a full video run before ranking or publishing cached results."""
    params = manifest["parameters"]
    if manifest.get("errors") != [] or manifest.get("reproducibility", {}).get("errors") != []:
        raise ManifestContractError("Performance run contains errors")
    if params.get("bitrate_validation") is not bitrate_validation:
        raise ManifestContractError("Performance run changed bitrate validation")
    target = params["encoder"].get("target_bitrate_bps") if bitrate_validation else None
    if bitrate_validation and (not is_integer(target) or target <= 0):
        raise ManifestContractError("Missing canonical bitrate")
    _validate_video_stage(
        manifest.get("warmup"),
        name="Warmup",
        frames=params["warmup_frames"],
        bitrate_bps=None,
        video_policy=video_policy,
    )
    measured = _validate_video_stage(
        manifest.get("measured"),
        name="Measured",
        frames=params["frames"],
        bitrate_bps=target,
        video_policy=video_policy,
    )
    output = measured.get("output")
    if (
        not isinstance(output, dict)
        or output.get("kind") != "output"
        or not is_integer(output.get("size_bytes"))
        or output["size_bytes"] <= 0
        or not isinstance(output.get("sha256"), str)
        or len(output["sha256"]) != 64
    ):
        raise ManifestContractError("Missing measured output identity or size")
    metrics = measured.get("metrics")
    if (
        not isinstance(metrics, dict)
        or not is_integer(metrics.get("processed_frames"))
        or metrics["processed_frames"] != params["frames"]
    ):
        raise ManifestContractError("Performance run processed frame count changed")
    wall = metrics.get("wall_time_sec")
    fps = metrics.get("end_to_end_fps")
    if not is_finite_number(wall) or wall <= 0:
        raise ManifestContractError("Performance run wall time must be positive and finite")
    if (
        not is_finite_number(fps)
        or fps <= 0
        or not math.isclose(fps, params["frames"] / wall, rel_tol=1e-12)
    ):
        raise ManifestContractError("Performance run FPS does not match its full-process wall time")
    if params.get(
        "nvml_sample_interval_ms"
    ) != video_policy.interval_ms or not valid_measured_sampling(
        metrics.get("nvml"),
        params.get("nvml_sample_interval_ms"),
        wall,
        max_compute_processes=params.get("max_compute_processes", 1),
        max_graphics_processes=params.get("max_graphics_processes", 0),
    ):
        raise ManifestContractError("Unverified NVML sampling or invalid throttle reasons")
    gpu = manifest["environment"].get("gpu")
    error = sensor_error(
        metrics["nvml"], gpu.get("power_limit_w") if isinstance(gpu, dict) else None
    )
    if error:
        raise ManifestContractError(error)
    _validate_resources(metrics)
    return params["frames"] / wall


def _tas_runtime_key(manifest: dict[str, Any]) -> str | None:
    """Compare native builds across stages without including the varying I/O profile."""
    if manifest.get("product") != "TheAnimeScripter":
        return None
    evidence = manifest.get("measured", {}).get("validation", {}).get("runtime_evidence")
    if not isinstance(evidence, dict):
        return None
    return json.dumps(
        [evidence.get(key) for key in ("source_revision", "adapter_sha256", "runtime")],
        sort_keys=True,
    )


def validate_media_counts(run: dict[str, Any], *, frames: int) -> None:
    """Compare the requested window to decoded frames and encoded packets."""
    validation = run.get("measured", {}).get("validation", {})
    observed = validation.get("observed") if isinstance(validation, dict) else None
    requested = run.get("parameters", {}).get("frames")
    if (
        not is_integer(requested)
        or requested != frames
        or not isinstance(observed, dict)
        or any(
            not is_integer(observed.get(key)) or observed[key] != frames
            for key in ("frame_count", "packet_count")
        )
    ):
        raise ManifestContractError("Product-output frame count or packet count changed")


def validate_tas_execution(run: dict[str, Any]) -> None:
    try:
        validate_recorded_tas(run)
    except (CompetitorError, TypeError, KeyError, AttributeError) as exc:
        raise ManifestContractError(f"TAS native execution differs: {exc}") from exc


def validate_run_manifest(
    manifest: dict[str, Any],
    *,
    expectation: RunExpectation,
    checksum_length: int | None = None,
) -> RunIdentity:
    """Validate one run and return its immutable identity."""
    if manifest.get("status") != "valid":
        raise ManifestContractError("Run manifest status is not valid")
    checks = {
        "product": (manifest.get("product"), expectation.product),
        "workload": (manifest.get("workload_id"), expectation.workload_id),
        "variant": (manifest.get("variant"), expectation.variant),
        "benchmark contract version": (
            manifest.get("benchmark_contract_version"),
            expectation.benchmark_contract_version,
        ),
        "run index": (manifest.get("run_index"), expectation.run_index),
    }
    for label, (actual, expected) in checks.items():
        if expected is not None and actual != expected:
            raise ManifestContractError(f"Run manifest changed {label}")
    if (
        expectation.require_reproducible
        and manifest.get("reproducibility", {}).get("publishable") is not True
    ):
        raise ManifestContractError("Run manifest is not reproducible")
    if (
        expectation.require_media_validation
        and manifest.get("measured", {}).get("validation", {}).get("valid") is not True
    ):
        raise ManifestContractError("Run manifest failed complete media validation")
    if expectation.execution_profile is not None:
        if expectation.implementation is None:
            raise ManifestContractError("Execution profile validation requires an implementation")
        validate_execution_profile(
            manifest,
            implementation=expectation.implementation,
            expected_profile=str(expectation.execution_profile["execution_profile"]),
            expected_values=expectation.execution_profile,
        )
    identity = extract_run_identity(
        manifest,
        checksum_length=checksum_length,
        require_workload_identity=expectation.require_workload_identity,
        require_warmup_frames=expectation.require_warmup_frames,
        require_hardware_environment=expectation.require_hardware_environment,
    )
    if expectation.require_media_validation:
        validate_media_counts(manifest, frames=identity.frames)
    if manifest.get("product") == "TheAnimeScripter" and (
        expectation.require_media_validation or expectation.video_policy is not None
    ):
        validate_tas_execution(manifest)
    if expectation.video_policy is not None:
        validate_video_measurement(
            manifest, bitrate_validation=True, video_policy=expectation.video_policy
        )
    return identity
