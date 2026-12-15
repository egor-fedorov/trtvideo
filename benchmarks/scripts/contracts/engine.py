"""TensorRT engine contracts shared by runners, quality gates, and diagnostics."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from benchmarks.scripts.runtime.environment import sha256_file
from benchmarks.scripts.workloads.manifest import find_clip_variant, find_model_variant


class EngineContractError(RuntimeError):
    """Raised when an engine or its build metadata violates the benchmark contract."""


def load_engine_contract(engine: Path) -> tuple[dict[str, Any], Path]:
    """Load and verify the sidecar emitted by build-engine."""
    sidecar_path = Path(f"{engine}.json")
    if not sidecar_path.is_file():
        raise EngineContractError(f"Engine sidecar not found: {sidecar_path}")
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EngineContractError(f"Cannot read JSON {sidecar_path}: {exc}") from exc
    if not isinstance(sidecar, dict):
        raise EngineContractError(f"Expected a JSON object in {sidecar_path}")

    expected_hash = sidecar.get("engine_sha256")
    actual_hash = sha256_file(engine)
    if expected_hash != actual_hash:
        raise EngineContractError(
            f"Engine SHA256 does not match sidecar: expected {expected_hash}, got {actual_hash}"
        )
    for tensor_name in ("input", "output"):
        shape = sidecar.get(tensor_name, {}).get("shape")
        if (
            not isinstance(shape, list)
            or len(shape) != 4
            or not all(isinstance(value, int) and value > 0 for value in shape)
        ):
            raise EngineContractError(f"Engine sidecar has invalid static {tensor_name} shape")
    return sidecar, sidecar_path


def validate_static_engine_contract(
    sidecar: dict[str, Any],
    manifest: dict[str, Any],
    variant_name: str,
    onnx_path: Path,
) -> None:
    """Verify the tensor contract required by comparative benchmarks."""
    if not onnx_path.is_file():
        raise EngineContractError(f"Canonical ONNX not found: {onnx_path}")
    validate_static_engine_metadata(sidecar, manifest, variant_name, sha256_file(onnx_path))


def validate_static_engine_metadata(
    sidecar: dict[str, Any], manifest: dict[str, Any], variant_name: str, onnx_sha256: str
) -> None:
    """Check the same model and bindings for local engines and archived sidecars."""
    model_variant = find_model_variant(manifest, variant_name)
    clip_variant = find_clip_variant(manifest, variant_name)
    output = clip_variant["benchmark_output"]
    expected_input = [
        1,
        3,
        model_variant["input_height"],
        model_variant["input_width"],
    ]
    expected_output = [1, 3, output["height"], output["width"]]
    if sidecar.get("input", {}).get("shape") != expected_input:
        raise EngineContractError("Engine input shape does not match workload")
    if sidecar.get("output", {}).get("shape") != expected_output:
        raise EngineContractError("Engine output shape does not match workload")
    if sidecar.get("io_precision") != "fp32" or any(
        sidecar[name].get("dtype") not in ("DataType.FLOAT", "float32")
        for name in ("input", "output")
    ):
        raise EngineContractError("Benchmark engine must keep FP32 input/output bindings")
    if sidecar.get("input_profile") is not None:
        raise EngineContractError("Benchmark engine must use a static full-frame shape")
    if sidecar.get("model_sha256") != onnx_sha256:
        raise EngineContractError("Engine was not built from the canonical ONNX")


def locked_onnx_sha256(lock: dict[str, Any], manifest: dict[str, Any], variant: str) -> str:
    """Find the unique FP16 graph for this workload, not just an equal-sized model."""
    expected = find_model_variant(manifest, variant)["fp16_path"]
    matches = [
        asset
        for asset in lock.get("assets", [])
        if isinstance(asset, dict)
        and asset.get("kind") == "onnx"
        and asset.get("variant") == variant
    ]
    if (
        lock.get("workload_id") != manifest["id"]
        or len(matches) != 1
        or matches[0].get("path") != expected
        or not re.fullmatch(r"[a-f0-9]{64}", str(matches[0].get("sha256")))
    ):
        raise EngineContractError("Canonical ONNX identity is missing or ambiguous in asset lock")
    return matches[0]["sha256"]


def validate_tas_engine_contract(
    sidecar: dict[str, Any],
    manifest: dict[str, Any],
    variant_name: str,
    onnx_path: Path,
    implementation_metadata: dict[str, Any],
) -> None:
    """Verify native TAS build provenance against the pinned implementation."""
    validate_static_engine_contract(sidecar, manifest, variant_name, onnx_path)
    if sidecar.get("builder") != "tas-native":
        raise EngineContractError("TAS engine must be built by the native TAS builder")
    if "stronglyTyped" not in sidecar.get("builder_flags", []):
        raise EngineContractError("TAS engine must be strongly typed")
    for tensor_name in ("input", "output"):
        if sidecar.get(tensor_name, {}).get("dtype") != "float32":
            raise EngineContractError(f"TAS engine {tensor_name} must have float32 bindings")

    expected_revision = implementation_metadata.get("source_revision")
    if not expected_revision or sidecar.get("tas_revision") != expected_revision:
        raise EngineContractError("TAS engine was built from a different upstream revision")
    if os.environ.get("TRTVIDEO_TAS_REVISION") != expected_revision:
        raise EngineContractError(
            "TAS runtime does not match the pinned upstream revision; rebuild the image"
        )

    runtime = sidecar.get("runtime")
    if not isinstance(runtime, dict):
        raise EngineContractError("TAS engine is missing runtime provenance")
    for package in ("tensorrt", "torch", "nelux"):
        expected_version = implementation_metadata.get(f"{package}_version")
        if not expected_version or runtime.get(package) != expected_version:
            raise EngineContractError(f"TAS engine {package} version does not match the pin")
    if sidecar.get("tensorrt_version") != runtime["tensorrt"]:
        raise EngineContractError("TAS engine TensorRT version contradicts its runtime provenance")
    ffmpeg = runtime.get("ffmpeg")
    if not isinstance(ffmpeg, str) or not ffmpeg.strip() or ffmpeg == "unknown":
        raise EngineContractError("TAS engine is missing FFmpeg provenance")
    if re.fullmatch(r"[0-9a-f]{64}", str(sidecar.get("adapter_sha256", ""))) is None:
        raise EngineContractError("TAS engine is missing adapter SHA256 provenance")
    from benchmarks.scripts.runners.tas_runtime import adapter_sha256, ffmpeg_sha256

    if sidecar["adapter_sha256"] != adapter_sha256():
        raise EngineContractError("TAS engine adapter SHA256 changed; rebuild the engine")
    if runtime.get("ffmpeg_sha256") != ffmpeg_sha256():
        raise EngineContractError("TAS engine FFmpeg SHA256 missing or changed; rebuild the engine")

    builder_base_image = sidecar.get("builder_base_image")
    runtime_base_image = os.environ.get("TRTVIDEO_BASE_IMAGE")
    if (
        not builder_base_image
        or builder_base_image == "unknown"
        or builder_base_image != runtime_base_image
    ):
        raise EngineContractError(
            "TAS engine was built with a different or unknown base image "
            f"({builder_base_image!r} != {runtime_base_image!r}); rebuild the engine"
        )
