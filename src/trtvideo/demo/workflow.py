"""Cached model preparation, engine build, inference, and reporting for the demo."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from trtvideo.artifacts import (
    locked_directory,
    sha256_file,
    staged_outputs,
    validate_destinations,
    write_atomic_text,
)
from trtvideo.cli.export_onnx import (
    PIXEL_UNSHUFFLE_EXPORT_METADATA_KEY,
    PIXEL_UNSHUFFLE_EXPORT_METADATA_VALUE,
)
from trtvideo.demo import DemoError
from trtvideo.demo.config import (
    DEMO_BITRATE_MBPS,
    DEMO_INPUT_HEIGHT,
    DEMO_INPUT_WIDTH,
    DEMO_OUTPUT_HEIGHT,
    DEMO_OUTPUT_WIDTH,
    MODEL_ATTRIBUTION,
    MODEL_LICENSE_URL,
    MODEL_NAME,
    MODEL_SCALE,
    MODEL_SHA256,
    MODEL_SIZE_BYTES,
    MODEL_URL,
    VIDEO_ATTRIBUTION,
    VIDEO_AUTHOR,
    VIDEO_DURATION_SECONDS,
    VIDEO_LICENSE,
    VIDEO_LICENSE_URL,
    VIDEO_MODIFICATIONS,
    VIDEO_NAME,
    VIDEO_SHA256,
    VIDEO_SIZE_BYTES,
    VIDEO_SOURCE_PAGE_URL,
    VIDEO_START_SECONDS,
    VIDEO_URL,
    DemoPaths,
    DemoVideoContract,
)
from trtvideo.demo.media import (
    build_demo_input_command,
    validate_demo_color_preservation,
    validate_demo_video,
)
from trtvideo.models.export_conformance import (
    EXPORT_CONTRACT_METADATA_KEY,
    EXPORT_CONTRACT_METADATA_VALUE,
    EXPORT_SCALE_METADATA_KEY,
    ExportConformanceError,
    export_tool_versions,
    validate_conformance_report,
)
from trtvideo.models.onnx_bundle import OnnxBundleError, inspect_onnx_bundle, parse_onnx_identity
from trtvideo.models.onnx_preparation import preparation_path, verified_fp16_preparation
from trtvideo.pinned_assets import download_verified, matches_pin
from trtvideo.runtime.build_device import BuildDevice, inspect_build_device


def _run(command: list[str]) -> None:
    print(f"\n$ {shlex.join(command)}", flush=True)
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise DemoError(f"command failed: {shlex.join(command)}") from exc


def verify_pinned_weights(path: Path) -> bool:
    """Return whether cached model weights exactly match the pinned source."""
    return matches_pin(path, size_bytes=MODEL_SIZE_BYTES, sha256=MODEL_SHA256)


def verify_pinned_video(path: Path) -> bool:
    """Return whether the cached live-action source matches the pinned transcode."""
    return matches_pin(path, size_bytes=VIDEO_SIZE_BYTES, sha256=VIDEO_SHA256)


def _download_pinned_asset(
    path: Path,
    *,
    label: str,
    url: str,
    size_bytes: int,
    sha256: str,
    force: bool,
) -> None:
    if matches_pin(path, size_bytes=size_bytes, sha256=sha256):
        print(f"Using verified {label}: {path}")
        return
    if path.exists() and not force:
        raise DemoError(f"cached {label} is invalid: {path}. Rerun with --force to replace it.")

    print(f"Downloading pinned {label} ({size_bytes / 1e6:.1f} MB)...")
    try:
        download_verified(
            path, url=url, user_agent="trtvideo-demo/1", size_bytes=size_bytes, sha256=sha256
        )
    except OSError as exc:
        raise DemoError(f"{label} download failed: {exc}") from exc
    print(f"Verified {label}: {path}")


def download_weights(path: Path, *, force: bool) -> None:
    """Download the pinned model and verify size plus SHA256 before use."""
    _download_pinned_asset(
        path,
        label=f"{MODEL_NAME} weights",
        url=MODEL_URL,
        size_bytes=MODEL_SIZE_BYTES,
        sha256=MODEL_SHA256,
        force=force,
    )


def download_video(path: Path, *, force: bool) -> None:
    """Download the pinned live-action source and verify its immutable identity."""
    _download_pinned_asset(
        path,
        label=f"{VIDEO_NAME} source video",
        url=VIDEO_URL,
        size_bytes=VIDEO_SIZE_BYTES,
        sha256=VIDEO_SHA256,
        force=force,
    )


def _valid_onnx(path: Path, *, fp16: bool) -> bool:
    if not path.is_file():
        return False
    try:
        import onnx
        from google.protobuf.message import DecodeError
    except ImportError:
        return False
    try:
        model = onnx.load(path, load_external_data=False)
    except (OSError, DecodeError):
        return False
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        return False
    metadata = {item.key: item.value for item in model.metadata_props}
    if metadata.get(EXPORT_CONTRACT_METADATA_KEY) != EXPORT_CONTRACT_METADATA_VALUE:
        return False
    if metadata.get(EXPORT_SCALE_METADATA_KEY) != str(MODEL_SCALE):
        return False
    if metadata.get(PIXEL_UNSHUFFLE_EXPORT_METADATA_KEY) != PIXEL_UNSHUFFLE_EXPORT_METADATA_VALUE:
        return False

    def shape(value: Any) -> list[int]:
        return [dimension.dim_value for dimension in value.type.tensor_type.shape.dim]

    if shape(model.graph.input[0]) != [1, 3, DEMO_INPUT_HEIGHT, DEMO_INPUT_WIDTH]:
        return False
    if shape(model.graph.output[0]) != [1, 3, DEMO_OUTPUT_HEIGHT, DEMO_OUTPUT_WIDTH]:
        return False
    if not fp16:
        return True
    if model.graph.input[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        return False
    if model.graph.output[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        return False
    return any(
        initializer.data_type == onnx.TensorProto.FLOAT16 for initializer in model.graph.initializer
    )


def _valid_export_conformance(paths: DemoPaths) -> bool:
    if not paths.export_conformance.is_file() or not paths.fp32_onnx.is_file():
        return False
    try:
        report = json.loads(paths.export_conformance.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            return False
        source = inspect_onnx_bundle(paths.fp32_onnx).identity()
        validate_conformance_report(
            report,
            model_name="realesrgan_x2plus",
            source_sha256=MODEL_SHA256,
            source_size_bytes=MODEL_SIZE_BYTES,
            exported_files={
                paths.fp32_onnx.name: (
                    source["graph_sha256"],
                    source["graph_size_bytes"],
                )
            },
            tool_versions=export_tool_versions(),
            expected_scale=MODEL_SCALE,
        )
        return parse_onnx_identity(report["exports"][0].get("onnx_bundle")) == source
    except (ExportConformanceError, OnnxBundleError, OSError, UnicodeError, json.JSONDecodeError):
        return False


def _valid_fp16_cache(paths: DemoPaths) -> bool:
    if not _valid_onnx(paths.fp16_onnx, fp16=True):
        return False
    try:
        verified_fp16_preparation(
            paths.fp16_onnx,
            source=inspect_onnx_bundle(paths.fp32_onnx).identity(),
            width=DEMO_INPUT_WIDTH,
            height=DEMO_INPUT_HEIGHT,
            scale=MODEL_SCALE,
        )
    except (OnnxBundleError, OSError):
        return False
    return True


def _valid_engine_cache(paths: DemoPaths, device: BuildDevice) -> bool:
    if not paths.engine.is_file() or not paths.engine_manifest.is_file():
        return False
    try:
        manifest = json.loads(paths.engine_manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(manifest, dict)
        and device.matches(manifest)
        and manifest.get("engine_sha256") == sha256_file(paths.engine)
        and manifest.get("model_sha256") == sha256_file(paths.fp16_onnx)
        and isinstance(manifest.get("input"), dict)
        and manifest["input"].get("shape") == [1, 3, DEMO_INPUT_HEIGHT, DEMO_INPUT_WIDTH]
        and isinstance(manifest.get("output"), dict)
        and manifest["output"].get("shape") == [1, 3, DEMO_OUTPUT_HEIGHT, DEMO_OUTPUT_WIDTH]
    )


def _ensure_cached(
    path: Path,
    validator: Callable[[], bool],
    command: list[str],
    *,
    force: bool,
) -> None:
    if not force and validator():
        print(f"Using validated cache: {path}")
        return
    _run(command)
    if not validator():
        raise DemoError(f"generated artifact failed validation: {path}")


def _prepare_input(paths: DemoPaths, *, force: bool) -> dict[str, Any]:
    contract = DemoVideoContract(DEMO_INPUT_WIDTH, DEMO_INPUT_HEIGHT)
    if not force and _valid_input_cache(paths):
        try:
            observed = validate_demo_video(paths.input_video, contract)
        except DemoError:
            pass
        else:
            print(f"Using validated input: {paths.input_video}")
            return observed

    with staged_outputs((paths.input_video, paths.input_manifest)) as staged:
        temporary = replace(
            paths,
            input_video=staged[paths.input_video],
            input_manifest=staged[paths.input_manifest],
        )
        _run(build_demo_input_command(temporary))
        observed = validate_demo_video(temporary.input_video, contract)
        _write_input_manifest(temporary, canonical=paths)
    return observed


def _input_manifest_contract(paths: DemoPaths) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source_sha256": VIDEO_SHA256,
        "source_size_bytes": VIDEO_SIZE_BYTES,
        "preparation_command": build_demo_input_command(paths),
    }


def _valid_input_cache(paths: DemoPaths) -> bool:
    if not paths.input_video.is_file() or not paths.input_manifest.is_file():
        return False
    try:
        manifest = json.loads(paths.input_manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(manifest, dict):
        return False
    return (
        all(manifest.get(key) == value for key, value in _input_manifest_contract(paths).items())
        and manifest.get("input_sha256") == sha256_file(paths.input_video)
        and manifest.get("input_size_bytes") == paths.input_video.stat().st_size
    )


def _write_input_manifest(paths: DemoPaths, *, canonical: DemoPaths | None = None) -> None:
    manifest = {
        **_input_manifest_contract(canonical or paths),
        "input_sha256": sha256_file(paths.input_video),
        "input_size_bytes": paths.input_video.stat().st_size,
    }
    write_atomic_text(paths.input_manifest, json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _prepare_model(paths: DemoPaths, *, force: bool) -> None:
    paths.onnx_dir.mkdir(parents=True, exist_ok=True)
    _ensure_cached(
        paths.fp32_onnx,
        lambda: _valid_onnx(paths.fp32_onnx, fp16=False) and _valid_export_conformance(paths),
        [
            sys.executable,
            "-m",
            "trtvideo.cli.export_onnx",
            "--model-path",
            str(paths.weights),
            "--output-dir",
            str(paths.onnx_dir),
            "--name",
            "realesrgan_x2plus",
            "--size",
            "1280x720",
        ],
        force=force,
    )
    with locked_directory(paths.onnx_dir):
        if not force and _valid_fp16_cache(paths):
            print(f"Using validated cache: {paths.fp16_onnx}")
            return
        # Only demo owns this cache. Never ask prepare-onnx to overwrite an
        # unreadable graph or relax its scale guard for user-provided paths.
        receipt = preparation_path(paths.fp16_onnx)
        outputs = (paths.fp16_onnx, receipt)
        validate_destinations(outputs, [paths.fp32_onnx, paths.export_conformance])
        with staged_outputs(outputs) as staged:
            graph = staged[paths.fp16_onnx]
            _run(
                [
                    sys.executable,
                    "-m",
                    "trtvideo.cli.prepare_onnx",
                    str(paths.fp32_onnx),
                    "--output-dir",
                    str(graph.parent),
                    "--precision",
                    "fp16",
                ]
            )
            if not _valid_fp16_cache(replace(paths, fp16_onnx=graph)):
                raise DemoError(f"generated artifact failed validation: {paths.fp16_onnx}")
            preparation_path(graph).replace(staged[receipt])


def _build_engine(paths: DemoPaths, *, gpu_id: int, force: bool) -> None:
    try:
        device = inspect_build_device(gpu_id)
    except RuntimeError as exc:
        raise DemoError(str(exc)) from exc
    if not force and _valid_engine_cache(paths, device):
        print(f"Using validated engine cache: {paths.engine}")
        return

    paths.engine.parent.mkdir(parents=True, exist_ok=True)
    paths.timing_cache.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            sys.executable,
            "-m",
            "trtvideo.cli.build_engine",
            "--gpu-id",
            str(gpu_id),
            str(paths.fp16_onnx),
            "--output",
            str(paths.engine),
            "--timing-cache",
            str(paths.timing_cache),
            *(["--fresh-timing-cache"] if force else []),
        ]
    )
    if not _valid_engine_cache(paths, device):
        raise DemoError("TensorRT engine or sidecar failed cache validation")


def process_command(paths: DemoPaths, gpu_id: int) -> list[str]:
    """Build the canonical demo inference command."""
    return [
        sys.executable,
        "-m",
        "trtvideo.cli.process",
        "--gpu-id",
        str(gpu_id),
        "--engine",
        str(paths.engine),
        "--input",
        str(paths.input_video),
        "--output",
        str(paths.output_video),
        "--bitrate-mbps",
        str(DEMO_BITRATE_MBPS),
        "--log-interval",
        "24",
    ]


def _run_process(paths: DemoPaths, *, gpu_id: int) -> None:
    paths.output_video.parent.mkdir(parents=True, exist_ok=True)
    _run(process_command(paths, gpu_id))


def _write_report(
    paths: DemoPaths,
    *,
    output_video: Path,
    destination: Path,
    input_observed: dict[str, Any],
    output_observed: dict[str, Any],
    color_preservation: dict[str, float],
) -> None:
    def asset(path: Path, *, canonical: Path | None = None) -> dict[str, Any]:
        return {
            "path": (canonical or path).relative_to(paths.root).as_posix(),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }

    report = {
        "schema_version": 3,
        "status": "valid",
        "model": {
            "name": MODEL_NAME,
            "source_url": MODEL_URL,
            "sha256": MODEL_SHA256,
            "attribution": MODEL_ATTRIBUTION,
            "license": MODEL_LICENSE_URL,
        },
        "video_source": {
            "name": VIDEO_NAME,
            "source_url": VIDEO_URL,
            "sha256": VIDEO_SHA256,
            "size_bytes": VIDEO_SIZE_BYTES,
            "source_page_url": VIDEO_SOURCE_PAGE_URL,
            "author": VIDEO_AUTHOR,
            "attribution": VIDEO_ATTRIBUTION,
            "license": VIDEO_LICENSE,
            "license_url": VIDEO_LICENSE_URL,
            "modifications": VIDEO_MODIFICATIONS,
            "excerpt_start_seconds": VIDEO_START_SECONDS,
            "excerpt_duration_seconds": VIDEO_DURATION_SECONDS,
        },
        "assets": {
            "weights": asset(paths.weights),
            "source_video": asset(paths.source_video),
            "onnx": asset(paths.fp16_onnx),
            "export_conformance": asset(paths.export_conformance),
            "engine": asset(paths.engine),
            "input": asset(paths.input_video),
            "input_manifest": asset(paths.input_manifest),
            "output": asset(output_video, canonical=paths.output_video),
        },
        "input": input_observed,
        "output": output_observed,
        "color_preservation": color_preservation,
    }
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_demo(root: Path, *, gpu_id: int, force: bool) -> DemoPaths:
    """Execute the complete cached model-to-video demonstration."""
    paths = DemoPaths.under(root)
    paths.root.mkdir(parents=True, exist_ok=True)
    with locked_directory(paths.root, wait=False):
        return _run_demo(paths, gpu_id=gpu_id, force=force)


def _run_demo(paths: DemoPaths, *, gpu_id: int, force: bool) -> DemoPaths:
    print(f"Model: {MODEL_ATTRIBUTION}")
    print(f"Model license: {MODEL_LICENSE_URL}")
    print(f"Video: {VIDEO_ATTRIBUTION}")
    print(f"Video license: {VIDEO_LICENSE} ({VIDEO_LICENSE_URL})")

    download_weights(paths.weights, force=force)
    download_video(paths.source_video, force=force)
    input_observed = _prepare_input(paths, force=force)
    _prepare_model(paths, force=force)
    _build_engine(paths, gpu_id=gpu_id, force=force)
    outputs = (paths.output_video, paths.report)
    validate_destinations(outputs, [paths.input_video, paths.engine])
    with staged_outputs(outputs) as staged:
        video = staged[paths.output_video]
        _run_process(replace(paths, output_video=video), gpu_id=gpu_id)
        output_observed = validate_demo_video(
            video, DemoVideoContract(DEMO_OUTPUT_WIDTH, DEMO_OUTPUT_HEIGHT)
        )
        color_preservation = validate_demo_color_preservation(
            input_observed["chroma"], output_observed["chroma"]
        )
        _write_report(
            paths,
            output_video=video,
            destination=staged[paths.report],
            input_observed=input_observed,
            output_observed=output_observed,
            color_preservation=color_preservation,
        )
    return paths
