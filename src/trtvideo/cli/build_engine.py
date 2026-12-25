#!/usr/bin/env python3
"""Compile ONNX to a TensorRT engine.

Builds an optimized engine for the current GPU. Compilation takes 5-15 minutes.

Usage:
    build-engine models/onnx/model_720p.onnx -o models/engines/model_720p.engine
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from trtvideo.artifacts import sha256_file, staged_outputs, validate_destinations
from trtvideo.models.color_domain import rgb_processing_versions
from trtvideo.models.onnx_bundle import (
    OnnxBundleError,
    OnnxIdentity,
    inspect_onnx_bundle,
)
from trtvideo.models.onnx_preparation import Preparation, preparation_path, read_preparation
from trtvideo.runtime.build_device import BuildDevice, inspect_build_device

if TYPE_CHECKING:
    import onnx
    import tensorrt as trt

TRT_LOGGER: trt.ILogger | None = None
_TRT_LOG_LEVEL: trt.ILogger.Severity
ShapeArg = tuple[str, tuple[int, ...]]
ProfileShapes = tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class BuilderSettings:
    opt_level: int = 5
    workspace_gib: int = 8

    def __post_init__(self) -> None:
        if not 0 <= self.opt_level <= 5:
            raise ValueError("--opt-level must be between 0 and 5")
        if not 0 < self.workspace_gib < 1 << 34:
            raise ValueError("--workspace-gib must be positive and fit in a 64-bit byte count")

    def metadata(self) -> dict[str, int]:
        return {
            "builder_optimization_level": self.opt_level,
            "workspace_limit_bytes": self.workspace_gib << 30,
        }


DEFAULT_SETTINGS = BuilderSettings()


def _load_tensorrt(*, quiet: bool = False, verbose: bool = False) -> trt.ILogger:
    """Keep one TensorRT logger alive and select its threshold for each build."""
    global TRT_LOGGER, _TRT_LOG_LEVEL
    import tensorrt as trt

    if quiet:
        _TRT_LOG_LEVEL = trt.Logger.WARNING
    elif verbose:
        _TRT_LOG_LEVEL = trt.Logger.VERBOSE
    else:
        _TRT_LOG_LEVEL = trt.Logger.INFO

    if TRT_LOGGER is None:
        # The SDK's default logger writes even errors to stdout.
        class BuildLogger(trt.ILogger):
            def log(self, severity: trt.ILogger.Severity, msg: str) -> None:
                if int(severity) <= int(_TRT_LOG_LEVEL):
                    stream = sys.stderr if int(severity) <= int(trt.Logger.WARNING) else sys.stdout
                    print(f"[TensorRT] [{severity.name}] {msg}", file=stream)

        TRT_LOGGER = BuildLogger()
    return TRT_LOGGER


def parse_shape_arg(value: str) -> ShapeArg:
    """Parse NAME:DIMxDIMx... TensorRT profile shape."""
    if ":" not in value:
        print(
            f"ERROR: Invalid shape '{value}'. Expected NAME:DIMxDIMx..., e.g. input:1x3x720x1280",
            file=sys.stderr,
        )
        sys.exit(1)

    name, dims_str = value.split(":", 1)
    if not name:
        print(f"ERROR: Invalid shape '{value}'. Tensor name is empty.", file=sys.stderr)
        sys.exit(1)

    try:
        dims = tuple(int(part) for part in dims_str.lower().split("x"))
    except ValueError:
        print(f"ERROR: Invalid shape '{value}'. Dimensions must be integers.", file=sys.stderr)
        sys.exit(1)

    if not dims or any(dim <= 0 for dim in dims):
        print(f"ERROR: Invalid shape '{value}'. Dimensions must be positive.", file=sys.stderr)
        sys.exit(1)

    return name, dims


def shape_has_dynamic_dims(shape: Iterable[int]) -> bool:
    """Return True when a TensorRT tensor shape contains dynamic axes."""
    return any(dim < 0 for dim in shape)


def validate_profile_shapes(
    input_tensor: trt.ITensor,
    min_shape: ShapeArg | None,
    opt_shape: ShapeArg | None,
    max_shape: ShapeArg | None,
) -> ProfileShapes | None:
    """Validate optional TensorRT optimization profile shapes."""
    if min_shape is None and opt_shape is None and max_shape is None:
        return None

    if min_shape is None or opt_shape is None or max_shape is None:
        print(
            "ERROR: Dynamic profile requires all three flags: "
            "--min-shape, --opt-shape, --max-shape",
            file=sys.stderr,
        )
        sys.exit(1)

    expected_name = input_tensor.name
    parsed = (
        ("--min-shape", min_shape),
        ("--opt-shape", opt_shape),
        ("--max-shape", max_shape),
    )
    for label, item in parsed:
        name, dims = item
        if name != expected_name:
            print(
                f"ERROR: {label} uses tensor '{name}', but ONNX input tensor is '{expected_name}'.",
                file=sys.stderr,
            )
            sys.exit(1)
        if len(dims) != len(input_tensor.shape):
            print(
                f"ERROR: {label} rank is {len(dims)}, "
                f"but ONNX input rank is {len(input_tensor.shape)}.",
                file=sys.stderr,
            )
            sys.exit(1)

    min_dims, opt_dims, max_dims = min_shape[1], opt_shape[1], max_shape[1]
    profile_axes = zip(min_dims, opt_dims, max_dims, strict=False)
    for axis, (min_dim, opt_dim, max_dim) in enumerate(profile_axes):
        if not (min_dim <= opt_dim <= max_dim):
            print(
                f"ERROR: Profile axis {axis} must satisfy min <= opt <= max, "
                f"got {min_dim} <= {opt_dim} <= {max_dim}.",
                file=sys.stderr,
            )
            sys.exit(1)

    return min_dims, opt_dims, max_dims


def _onnx_tensor_elem_type(tensor: onnx.ValueInfoProto) -> int | None:
    if not tensor.type.HasField("tensor_type"):
        return None
    return int(tensor.type.tensor_type.elem_type) or None


def _onnx_model_precision(model: onnx.ModelProto) -> str:
    """Infer model compute precision from ONNX tensor and initializer dtypes."""
    import onnx

    has_fp16 = False
    has_fp32 = False
    graph = model.graph

    for initializer in graph.initializer:
        if initializer.data_type == onnx.TensorProto.FLOAT16:
            has_fp16 = True
        elif initializer.data_type == onnx.TensorProto.FLOAT:
            has_fp32 = True

    for tensor in (*graph.input, *graph.output, *graph.value_info):
        elem_type = _onnx_tensor_elem_type(tensor)
        if elem_type == onnx.TensorProto.FLOAT16:
            has_fp16 = True
        elif elem_type == onnx.TensorProto.FLOAT:
            has_fp32 = True

    if has_fp16:
        return "fp16"
    if has_fp32:
        return "fp32"
    return "unknown"


def infer_onnx_precision(onnx_path: str) -> str:
    """Infer source ONNX precision for engine manifest metadata."""
    import onnx

    return _onnx_model_precision(onnx.load(onnx_path, load_external_data=False))


def _trt_dtype_precision(dtype: trt.DataType) -> str:
    import tensorrt as trt

    if dtype == trt.DataType.HALF:
        return "fp16"
    if dtype == trt.DataType.FLOAT:
        return "fp32"
    return str(dtype)


def _engine_io_precision(input_dtype: trt.DataType, output_dtype: trt.DataType) -> str:
    input_precision = _trt_dtype_precision(input_dtype)
    output_precision = _trt_dtype_precision(output_dtype)
    if input_precision == output_precision:
        return input_precision
    return "mixed"


def load_timing_cache(
    config: trt.IBuilderConfig,
    timing_cache_path: str | None,
    device: BuildDevice,
    fresh: bool,
    settings: BuilderSettings = DEFAULT_SETTINGS,
    *,
    quiet: bool = False,
) -> None:
    """Attach an optional TensorRT timing cache to the builder config."""
    if timing_cache_path is None:
        return

    cache_data = b""
    if not fresh and Path(timing_cache_path).is_file():
        try:
            record = json.loads(Path(f"{timing_cache_path}.json").read_bytes())
        except (FileNotFoundError, ValueError):
            record = None
        if (
            isinstance(record, dict)
            and record.get("schema_version") == 2
            and device.matches(record)
            and all(record.get(k) == v for k, v in settings.metadata().items())
        ):
            candidate = Path(timing_cache_path).read_bytes()
            if hashlib.sha256(candidate).hexdigest() == record.get("sha256"):
                cache_data = candidate
    action = "reusing verified" if cache_data else "starting fresh at"
    if not quiet:
        print(f"  Timing cache: {action} {timing_cache_path}")

    cache = config.create_timing_cache(cache_data)
    if cache is None or not config.set_timing_cache(cache, False):
        raise ValueError("TensorRT could not create or attach the requested timing cache")


def save_timing_cache(config: trt.IBuilderConfig, staged_path: Path) -> None:
    cache = config.get_timing_cache()
    if cache is None:
        raise ValueError("TensorRT did not return the requested timing cache")
    serialized_cache = cache.serialize()
    if serialized_cache is None:
        raise ValueError("TensorRT could not serialize the requested timing cache")
    staged_path.write_bytes(serialized_cache)


def profile_manifest(profile_shapes: ProfileShapes | None) -> dict[str, list[int]] | None:
    """Serialize TensorRT profile shapes for engine manifest."""
    if profile_shapes is None:
        return None

    profile_min, profile_opt, profile_max = profile_shapes
    return {
        "min": list(profile_min),
        "opt": list(profile_opt),
        "max": list(profile_max),
    }


def write_engine_manifest(
    *,
    manifest_path: Path,
    onnx_path: str,
    onnx_identity: OnnxIdentity,
    preparation: Preparation | None,
    engine_path: str,
    staged_engine: Path,
    input_tensor: trt.ITensor,
    output_tensor: trt.ITensor,
    profile_shapes: ProfileShapes | None,
    precision: str,
    io_precision: str,
    timing_cache_path: str | None,
    device: BuildDevice,
    settings: BuilderSettings,
    color_domains: tuple[str, ...] = (),
) -> dict[str, object]:
    """Write a sidecar manifest with engine compatibility metadata."""
    preprocess, postprocess = rgb_processing_versions(declared_domains=bool(color_domains))
    manifest: dict[str, object] = {
        "schema_version": 1,
        "engine_path": engine_path,
        "engine_sha256": sha256_file(staged_engine),
        "onnx_path": onnx_path,
        "model_sha256": onnx_identity["graph_sha256"],
        "onnx_bundle": onnx_identity,
        "onnx_opset": None,
        **device.metadata(),
        "precision": precision,
        "io_precision": io_precision,
        "input": {
            "name": input_tensor.name,
            "shape": list(input_tensor.shape),
            "dtype": str(input_tensor.dtype),
        },
        "output": {
            "name": output_tensor.name,
            "shape": list(output_tensor.shape),
            "dtype": str(output_tensor.dtype),
        },
        "input_profile": profile_manifest(profile_shapes),
        "builder_flags": [],
        **settings.metadata(),
        "timing_cache": timing_cache_path,
        "preprocess_version": preprocess,
        "postprocess_version": postprocess,
    }
    if preparation is not None:
        manifest["onnx_preparation"] = preparation
    if color_domains:
        manifest["model_color_domains"] = sorted(set(color_domains))

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return manifest


def build_engine(
    onnx_path: str,
    engine_path: str,
    min_shape: ShapeArg | None = None,
    opt_shape: ShapeArg | None = None,
    max_shape: ShapeArg | None = None,
    timing_cache_path: str | None = None,
    manifest_path: str | None = None,
    *,
    gpu_id: int = 0,
    fresh_timing_cache: bool = False,
    settings: BuilderSettings = DEFAULT_SETTINGS,
    color_domains: tuple[str, ...] = (),
    quiet: bool = False,
    verbose: bool = False,
) -> bool:
    """Compile an ONNX file to a TensorRT engine.

    Args:
        onnx_path: Path to the input .onnx file.
        engine_path: Path to save the .engine file.
        min_shape: Optional optimization profile min shape.
        opt_shape: Optional optimization profile opt shape.
        max_shape: Optional optimization profile max shape.
        timing_cache_path: Optional TensorRT timing cache path.
        manifest_path: Optional sidecar manifest path.
        quiet: Suppress progress while retaining TensorRT warnings and errors.
        verbose: Include verbose TensorRT diagnostics.

    Returns:
        True on success, False on error.
    """
    from trtvideo.models.color_domain import COLOR_DOMAINS

    def progress(message: str) -> None:
        if not quiet:
            print(message)

    if color_domains and (not manifest_path or any(d not in COLOR_DOMAINS for d in color_domains)):
        raise ValueError("Valid model color domains require an engine manifest")
    source = Path(onnx_path).absolute()
    bundle = inspect_onnx_bundle(source)
    source_identity = bundle.identity()
    engine_dest = Path(engine_path)
    cache_dest = Path(timing_cache_path) if timing_cache_path is not None else None
    cache_record = Path(f"{cache_dest}.json") if cache_dest is not None else None
    manifest_dest = Path(manifest_path) if manifest_path is not None else None
    outputs = [
        dest for dest in (engine_dest, cache_dest, cache_record, manifest_dest) if dest is not None
    ]
    validate_destinations(
        outputs,
        [
            source,
            preparation_path(source),
            *(source.parent / f.location for f in bundle.external_files),
        ],
    )
    preparation = read_preparation(source, source_identity)
    import tensorrt as trt

    logger = _load_tensorrt(quiet=quiet, verbose=verbose)
    device = inspect_build_device(gpu_id, select=True)
    builder = trt.Builder(logger)
    network = builder.create_network()
    if network is None:
        print("  ERROR: Failed to create TensorRT network.", file=sys.stderr)
        return False
    parser = trt.OnnxParser(network, logger)

    # Parse ONNX
    progress(f"  Parsing ONNX: {onnx_path}")
    if not parser.parse_from_file(str(source)):
        print("  ERROR: TensorRT could not parse the ONNX graph.", file=sys.stderr)
        for i in range(parser.num_errors):
            print(f"  ONNX Parse Error: {parser.get_error(i)}", file=sys.stderr)
        return False
    num_inputs, num_outputs = network.num_inputs, network.num_outputs
    if (num_inputs, num_outputs) != (1, 1):
        print(
            "  ERROR: trtvideo requires exactly one input and one output tensor; "
            f"parsed network has inputs={num_inputs}, outputs={num_outputs}.",
            file=sys.stderr,
        )
        return False

    # Builder config
    config = builder.create_builder_config()
    if config is None:
        print("  ERROR: Failed to create TensorRT builder config.", file=sys.stderr)
        return False
    workspace_bytes = settings.workspace_gib << 30
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    if config.get_memory_pool_limit(trt.MemoryPoolType.WORKSPACE) != workspace_bytes:
        raise ValueError(f"TensorRT did not apply --workspace-gib {settings.workspace_gib}")
    config.builder_optimization_level = settings.opt_level
    load_timing_cache(config, timing_cache_path, device, fresh_timing_cache, settings, quiet=quiet)
    progress(
        f"  Optimization level: {settings.opt_level}; workspace limit: {settings.workspace_gib} GiB"
    )

    input_tensor = network.get_input(0)
    output_tensor = network.get_output(0)
    if input_tensor is None or output_tensor is None:
        print(
            "  ERROR: Parsed ONNX network must have an input and an output tensor.", file=sys.stderr
        )
        return False
    precision = infer_onnx_precision(onnx_path)
    io_precision = _engine_io_precision(input_tensor.dtype, output_tensor.dtype)

    # Log input/output shapes
    progress(f"  Precision: {precision}")
    progress(f"  I/O precision: {io_precision}")
    progress(f"  Input:  {input_tensor.name} {input_tensor.shape} {input_tensor.dtype}")
    progress(f"  Output: {output_tensor.name} {output_tensor.shape} {output_tensor.dtype}")

    if preparation is not None and (factor := preparation["scale"]) is not None:
        width, height = preparation["width"], preparation["height"]
        if tuple(input_tensor.shape) != (1, 3, height, width) or tuple(output_tensor.shape) != (
            1,
            3,
            height * factor,
            width * factor,
        ):
            raise OnnxBundleError(
                f"TensorRT dimensions {tuple(input_tensor.shape)} -> {tuple(output_tensor.shape)} "
                f"disagree with ONNX preparation ({width}x{height}, {factor}x)"
            )

    profile_shapes = validate_profile_shapes(input_tensor, min_shape, opt_shape, max_shape)

    if shape_has_dynamic_dims(input_tensor.shape):
        print(
            "Video processing with trtvideo requires static shapes, not a dynamic engine.",
            file=sys.stderr,
        )
        if profile_shapes is None:
            print(
                "  ERROR: dynamic ONNX input has no optimization profile.\n"
                "  For an x2 video model at 720p, prepare static ONNX in the model-tools image:\n"
                f"    trtvideo prepare-onnx {shlex.quote(onnx_path)} --size 1280x720 --scale 2\n"
                "  For another TensorRT consumer, supply --min-shape, --opt-shape and --max-shape.",
                file=sys.stderr,
            )
            return False

        profile = builder.create_optimization_profile()
        if profile is None:
            print("  ERROR: Failed to create TensorRT optimization profile.", file=sys.stderr)
            return False
        profile_min, profile_opt, profile_max = profile_shapes
        try:
            profile.set_shape(input_tensor.name, profile_min, profile_opt, profile_max)
        except ValueError as exc:
            print(
                f"  ERROR: TensorRT rejected the optimization profile shapes: {exc}",
                file=sys.stderr,
            )
            return False
        if config.add_optimization_profile(profile) < 0:
            print("  ERROR: TensorRT rejected the optimization profile.", file=sys.stderr)
            return False
        progress(f"  Profile min: {profile_min}")
        progress(f"  Profile opt: {profile_opt}")
        progress(f"  Profile max: {profile_max}")
    elif profile_shapes is not None:
        print(
            "  WARNING: Static ONNX input shape detected; ignoring optimization profile.",
            file=sys.stderr,
        )

    # Compile
    serialized_engine = builder.build_serialized_network(network, config)

    if serialized_engine is None:
        print("  ERROR: Compilation failed!", file=sys.stderr)
        return False

    if manifest_path is not None and inspect_onnx_bundle(source).identity() != source_identity:
        raise OnnxBundleError("ONNX graph or external data changed during the engine build")

    with staged_outputs(outputs) as staged:
        size_mb = staged[engine_dest].write_bytes(serialized_engine) / (1024 * 1024)
        if cache_dest is not None and cache_record is not None:
            save_timing_cache(config, staged[cache_dest])
            staged[cache_record].write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        **device.metadata(),
                        **settings.metadata(),
                        "sha256": sha256_file(staged[cache_dest]),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        if manifest_dest is not None:
            write_engine_manifest(
                manifest_path=staged[manifest_dest],
                onnx_path=onnx_path,
                onnx_identity=source_identity,
                preparation=preparation,
                engine_path=engine_path,
                staged_engine=staged[engine_dest],
                input_tensor=input_tensor,
                output_tensor=output_tensor,
                profile_shapes=profile_shapes,
                precision=precision,
                io_precision=io_precision,
                timing_cache_path=timing_cache_path,
                device=device,
                settings=settings,
                color_domains=color_domains,
            )
    progress(f"  Engine saved: {engine_path} ({size_mb:.1f} MB)")
    if cache_dest is not None:
        progress(f"  Timing cache saved: {cache_dest}")
    if manifest_dest is not None:
        progress(f"  Manifest saved: {manifest_dest}")
    return True


def main(argv: Sequence[str] | None = None, *, prog: str = "build-engine") -> None:
    from trtvideo.models.color_domain import COLOR_DOMAINS

    parser = argparse.ArgumentParser(
        prog=prog,
        description="Build a TensorRT engine from ONNX.",
        epilog="Video processing requires static shapes. Dynamic profiles are for other consumers.",
    )
    parser.add_argument("onnx", help="Path to ONNX file")
    parser.add_argument("--gpu-id", type=int, default=0, help="Visible CUDA GPU index (default: 0)")
    parser.add_argument(
        "--opt-level",
        type=int,
        default=DEFAULT_SETTINGS.opt_level,
        choices=range(6),
        help="TensorRT tactic search level (default: %(default)s)",
    )
    parser.add_argument(
        "--workspace-gib",
        type=int,
        default=DEFAULT_SETTINGS.workspace_gib,
        metavar="GiB",
        help="Tactic workspace in whole GiB; not a total VRAM cap (default: %(default)s)",
    )
    parser.add_argument(
        "--fresh-timing-cache", action="store_true", help="Do not load the existing --timing-cache"
    )
    parser.add_argument(
        "-o", "--output", default=None, help="Path to .engine file (default: next to ONNX)"
    )
    parser.add_argument(
        "--min-shape",
        help="Optimization profile min shape, e.g. input:1x3x360x640",
    )
    parser.add_argument(
        "--opt-shape",
        help="Optimization profile opt shape, e.g. input:1x3x720x1280",
    )
    parser.add_argument(
        "--max-shape",
        help="Optimization profile max shape, e.g. input:1x3x1080x1920",
    )
    parser.add_argument(
        "--timing-cache",
        default=None,
        help="Path to TensorRT timing cache file",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Path to engine manifest JSON (default: <engine>.json)",
    )
    parser.add_argument(
        "--no-manifest",
        action="store_true",
        help="Do not write engine manifest JSON",
    )
    verbosity = parser.add_mutually_exclusive_group()
    parser.add_argument(
        "--model-color-domain",
        action="append",
        choices=COLOR_DOMAINS,
        help="Declare a supported input AND output RGB domain (repeatable; default: SDR only)",
    )
    verbosity.add_argument("--verbose", action="store_true", help="Verbose output")
    verbosity.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress and keep warnings and errors on stderr",
    )
    args = parser.parse_args(argv)
    try:
        settings = BuilderSettings(args.opt_level, args.workspace_gib)
    except ValueError as exc:
        parser.error(str(exc))
    if args.no_manifest and args.model_color_domain:
        parser.error("--model-color-domain requires an engine manifest")
    if args.gpu_id < 0 or (args.fresh_timing_cache and not args.timing_cache):
        parser.error(
            "--gpu-id must be non-negative and --fresh-timing-cache requires --timing-cache"
        )

    if not os.path.exists(args.onnx):
        print(f"ERROR: File not found: {args.onnx}", file=sys.stderr)
        sys.exit(1)

    if args.output is None:
        args.output = os.path.splitext(args.onnx)[0] + ".engine"

    import tensorrt as trt

    if not args.quiet:
        print(f"TensorRT version: {trt.__version__}\n")
        print(f"=== {os.path.basename(args.onnx)} ===")

    parsed_min = parse_shape_arg(args.min_shape) if args.min_shape else None
    parsed_opt = parse_shape_arg(args.opt_shape) if args.opt_shape else None
    parsed_max = parse_shape_arg(args.max_shape) if args.max_shape else None
    manifest_path = None if args.no_manifest else (args.manifest or f"{args.output}.json")
    # Profile validation needs the parsed network input, so it happens inside build_engine.
    try:
        success = build_engine(
            args.onnx,
            args.output,
            parsed_min,
            parsed_opt,
            parsed_max,
            timing_cache_path=args.timing_cache,
            manifest_path=manifest_path,
            gpu_id=args.gpu_id,
            fresh_timing_cache=args.fresh_timing_cache,
            settings=settings,
            color_domains=tuple(args.model_color_domain or ()),
            quiet=args.quiet,
            verbose=args.verbose,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"ERROR: {exc}")
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
