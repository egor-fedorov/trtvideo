#!/usr/bin/env python3
"""Prepare static and optionally mixed-precision ONNX models.

If input dimensions are dynamic, creates files with fixed target sizes.
If already static, reports and does nothing unless FP16 conversion is requested.

Usage:
    prepare-onnx models/onnx/model.onnx
    prepare-onnx models/onnx/model.onnx --size 1280x720
    prepare-onnx models/onnx/model.onnx --size 1280x720 --precision fp16
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from trtvideo.models.onnx_bundle import OnnxBundleError, inspect_onnx_bundle
from trtvideo.models.onnx_contract import read_onnx_contract
from trtvideo.models.onnx_preparation import KEEP_IO_TYPES_FOR_FP16, record_preparation

if TYPE_CHECKING:
    from onnx import GraphProto, NodeProto


class TargetSpec(TypedDict):
    name: str
    h: int
    w: int


TARGETS: list[TargetSpec] = [
    {"name": "720p", "h": 720, "w": 1280},
    {"name": "1080p", "h": 1080, "w": 1920},
]
ONNXPrecision = Literal["fp32", "fp16"]
FLOAT16_TRUNCATION_WARNING = r"the float32 number .* will be truncated to .*"


def parse_size(size: str) -> TargetSpec:
    """Parse a WIDTHxHEIGHT target size."""
    normalized = size.lower().replace("*", "x")
    try:
        w_str, h_str = normalized.split("x", 1)
        w, h = int(w_str), int(h_str)
    except ValueError:
        print(
            f"ERROR: Invalid --size '{size}'. Expected WIDTHxHEIGHT, e.g. 1280x720.",
            file=sys.stderr,
        )
        sys.exit(1)

    if w <= 0 or h <= 0:
        print(
            f"ERROR: Invalid --size '{size}'. Width and height must be positive.", file=sys.stderr
        )
        sys.exit(1)

    name = f"{w}x{h}"
    if (w, h) == (1280, 720):
        name = "720p"
    elif (w, h) == (1920, 1080):
        name = "1080p"

    return {"name": name, "h": h, "w": w}


def output_path_for_variant(
    output_dir: str,
    basename: str,
    variant_name: str | None,
    precision: ONNXPrecision,
) -> str:
    """Return output ONNX path for a static or converted variant."""
    suffixes: list[str] = []
    if variant_name:
        suffixes.append(variant_name)
    if precision == "fp16":
        suffixes.append("fp16")
    suffix = f"_{'_'.join(suffixes)}" if suffixes else ""
    return os.path.join(output_dir, f"{basename}{suffix}.onnx")


def _fp16_converter() -> Any:
    try:
        from onnxconverter_common import float16
    except ImportError as exc:
        raise OnnxBundleError(
            "FP16 conversion requires onnxconverter-common. Install trtvideo[export] "
            "or use the trtvideo-model-tools image."
        ) from exc
    return float16


def _graph_nodes(graph: GraphProto) -> Iterator[NodeProto]:
    for node in graph.node:
        yield node
        for attr in node.attribute:
            if attr.HasField("g"):
                yield from _graph_nodes(attr.g)
            for subgraph in attr.graphs:
                yield from _graph_nodes(subgraph)


def _name_unnamed_nodes(graph: GraphProto) -> None:
    # The converter derives Cast outputs from both tensor and consumer node names.
    nodes = list(_graph_nodes(graph))
    if all(node.name for node in nodes):
        return
    names = {name for node in nodes for name in (node.name, *node.input, *node.output)}
    prefix = "trtvideo_node_"
    while any(prefix in name for name in names):
        prefix = "_" + prefix
    for index, node in enumerate(nodes):
        if not node.name:
            node.name = f"{prefix}{index}"


def convert_to_mixed_precision(source_path: str, output_path: str) -> None:
    """Convert FP32 ONNX to mixed-precision FP16 without running inference."""
    import onnx

    float16 = _fp16_converter()
    model = onnx.load(source_path)
    _name_unnamed_nodes(model.graph)
    with warnings.catch_warnings():
        # These messages report the expected clamping of constants below FP16 range.
        warnings.filterwarnings(
            "ignore",
            message=FLOAT16_TRUNCATION_WARNING,
            category=UserWarning,
        )
        converted_model = float16.convert_float_to_float16(
            model,
            keep_io_types=KEEP_IO_TYPES_FOR_FP16,
        )
    onnx.save(converted_model, output_path)


def save_static_variant(
    *,
    onnx_module: Any,
    update_model_dims_module: Any,
    source_path: str,
    output_path: str,
    inp_name: str,
    out_name: str,
    input_h: int,
    input_w: int,
    scale: int,
) -> None:
    """Save one static-shape ONNX variant."""
    h_out, w_out = input_h * scale, input_w * scale
    model = onnx_module.load(source_path)
    model = update_model_dims_module.update_inputs_outputs_dims(
        model,
        {inp_name: [1, 3, input_h, input_w]},
        {out_name: [1, 3, h_out, w_out]},
    )
    onnx_module.save(model, output_path)


def main(argv: Sequence[str] | None = None, *, prog: str = "prepare-onnx") -> None:
    parser = argparse.ArgumentParser(
        prog=prog, description="Prepare static ONNX models for TensorRT"
    )
    parser.add_argument("onnx_path", help="Path to source ONNX file")
    parser.add_argument(
        "--output-dir", "--output_dir", default="./models/onnx", help="Output directory"
    )
    parser.add_argument(
        "--scale",
        type=int,
        help="Positive integer scale; required if ONNX shapes and metadata do not establish it",
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16"],
        default="fp32",
        help=(
            "Output ONNX precision. fp16 rewrites float tensors to FP16 and keeps "
            "input/output tensors as FP32."
        ),
    )
    parser.add_argument(
        "--size",
        action="append",
        default=[],
        help=(
            "Target input size WIDTHxHEIGHT. Can be repeated. Defaults: 1280x720 and "
            "1920x1080, subject to fixed dimensions and shared ONNX symbols."
        ),
    )
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("--verbose", action="store_true", help="Verbose output")
    verbosity.add_argument("--quiet", action="store_true", help="Minimal output")
    args = parser.parse_args(argv)
    try:
        _prepare(args)
    except OnnxBundleError as exc:
        sys.exit(f"ERROR: {exc}")


def _check_graph(path: Path) -> None:
    import onnx

    try:
        onnx.checker.check_model(str(path), full_check=True)
        model = onnx.load(path, load_external_data=False)
        # full_check does not propagate Shape values into Reshape or Resize.
        onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as exc:
        raise OnnxBundleError(f"ONNX validation failed for {path.name}: {exc}") from exc
    if any(op.domain not in ("", "ai.onnx") for op in model.opset_import):
        print(
            "WARNING: ONNX cannot verify all custom operator shapes; "
            "build-engine will check the TensorRT dimensions.",
            file=sys.stderr,
        )


def _prepare(args: argparse.Namespace) -> None:
    if not os.path.exists(args.onnx_path):
        print(f"ERROR: File not found: {args.onnx_path}", file=sys.stderr)
        sys.exit(1)

    def log(*a, **kw):
        if not args.quiet:
            print(*a, **kw)

    if args.scale is not None and args.scale <= 0:
        raise OnnxBundleError("--scale must be a positive integer")
    if args.precision == "fp16":
        _fp16_converter()  # Fail before reading weights or creating any output.
    import onnx
    from onnx.tools import update_model_dims

    source = Path(args.onnx_path)
    before = inspect_onnx_bundle(source).identity()
    contract = read_onnx_contract(source)
    log(f"File:   {source}")
    log(f"Input:  {contract.input_name} {contract.input_shape}")
    log(f"Output: {contract.output_name} {contract.output_shape}")
    log(f"Precision: {args.precision}")

    # Resolve all requested sizes before publishing any variants. A fixed H/W pair
    # (e.g. dynamic batch only) collapses the default presets into one target.
    requested = [parse_size(size) for size in args.size]
    variants = dict.fromkeys(
        contract.resolve(
            scale=args.scale,
            size=(target["w"], target["h"]) if requested else None,
            defaults=(target["w"], target["h"]),
        )
        for target in requested or TARGETS
    )
    if not contract.dynamic and args.precision == "fp32":
        _check_graph(source)
        log("\nDimensions are already static. Ready for build-engine.")
        return

    for width, height, scale in variants:
        name = parse_size(f"{width}x{height}")["name"] if contract.dynamic else None
        output = Path(output_path_for_variant(args.output_dir, source.stem, name, args.precision))
        with record_preparation(
            source,
            before,
            output,
            width=width,
            height=height,
            scale=scale,
            precision=args.precision,
        ) as staged:
            static = source
            if contract.dynamic:
                static = staged.with_suffix(".fp32.onnx") if args.precision == "fp16" else staged
                save_static_variant(
                    onnx_module=onnx,
                    update_model_dims_module=update_model_dims,
                    source_path=str(source),
                    output_path=str(static),
                    inp_name=contract.input_name,
                    out_name=contract.output_name,
                    input_h=height,
                    input_w=width,
                    scale=scale,
                )
            _check_graph(static)
            if args.precision == "fp16":
                convert_to_mixed_precision(str(static), str(staged))
                _check_graph(staged)

        size_mb = output.stat().st_size / (1024 * 1024)
        log(
            f"  {width}x{height} -> {width * scale}x{height * scale} "
            f"| {args.precision}  [{size_mb:.1f} MB]  {output}"
        )

    log(f"\nDone. Next step: build-engine {args.output_dir}/<model>.onnx")


if __name__ == "__main__":
    main()
