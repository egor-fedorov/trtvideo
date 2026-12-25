#!/usr/bin/env python3
"""Export a Spandrel-supported image upscaler to static ONNX variants.

Creates ONNX files for selected resolutions, defaulting to 720p and 1080p.

Usage:
    export-onnx --model_path models/pretrained/model.pth --name model
    export-onnx --model_path models/pretrained/model.pth --size 1280x720
"""

import argparse
import os
import tempfile
from collections.abc import Sequence
from importlib.util import find_spec
from pathlib import Path, PureWindowsPath
from typing import Any, cast

from trtvideo.artifacts import locked_directory, sha256_file, validate_destinations
from trtvideo.cli.prepare_onnx import TARGETS, TargetSpec, parse_size
from trtvideo.models.export_conformance import (
    EXPORT_CONTRACT_METADATA_KEY,
    EXPORT_CONTRACT_METADATA_VALUE,
    EXPORT_PROBE_HEIGHT,
    EXPORT_PROBE_WIDTH,
    EXPORT_SCALE_METADATA_KEY,
    build_conformance_report,
    compare_outputs,
    conformance_report_path,
    deterministic_probe,
    infer_upscale_scale,
    write_conformance_report,
)
from trtvideo.models.onnx_bundle import inspect_onnx_bundle, stage_onnx_publication

PIXEL_UNSHUFFLE_EXPORT_METADATA_KEY = "trtvideo.pixel_unshuffle_order"
PIXEL_UNSHUFFLE_EXPORT_METADATA_VALUE = "channel-major-v1"
PIXEL_UNSHUFFLE_TRANSPOSE_PERMUTATION = (0, 1, 3, 5, 2, 4)


def missing_export_modules() -> list[str]:
    modules = ("torch", "torchvision", "onnx", "onnxruntime", "onnxscript", "spandrel")
    return [name for name in modules if find_spec(name) is None]


def load_model(model_path: str) -> Any:
    """Load an image-to-image model supported by Spandrel.

    Args:
        model_path: Path to .pth weights file.

    Returns:
        PyTorch module in eval mode.
    """
    import spandrel

    descriptor = spandrel.ModelLoader().load_from_file(model_path)
    if not isinstance(descriptor, spandrel.ImageModelDescriptor):
        raise TypeError(f"Expected an image-to-image model, got {type(descriptor).__name__}")

    # torch.onnx.export expects torch.nn.Module. Spandrel returns a descriptor wrapper;
    # descriptor.model is the underlying loaded module.
    descriptor.eval()
    model = descriptor.model
    model.eval()
    return model


def freeze_reparameterized_convs(model: Any) -> int:
    """Replace mutable Spandrel Conv3XC blocks with their fused eval convolutions."""
    import torch
    from torch import nn

    replaced = 0

    def freeze_children(module: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(module.named_children()):
            update_params = getattr(child, "update_params", None)
            eval_conv = getattr(child, "eval_conv", None)
            if (
                type(child).__name__ != "Conv3XC"
                or not callable(update_params)
                or not isinstance(eval_conv, nn.Module)
            ):
                freeze_children(child)
                continue

            # Conv3XC normally rewrites fused weights in every eval forward. Capture
            # that equivalent graph once so torch.export sees no module mutations.
            with torch.no_grad():
                update_params()
            layers: list[nn.Module] = [eval_conv]
            if bool(getattr(child, "has_relu", False)):
                layers.append(nn.LeakyReLU(negative_slope=0.05))
            setattr(module, name, nn.Sequential(*layers))
            replaced += 1

    freeze_children(model)
    return replaced


def _translate_pixel_unshuffle(self: Any, downscale_factor: int) -> Any:
    """Translate aten.pixel_unshuffle while preserving PyTorch channel order."""
    from onnxscript import INT64
    from onnxscript import opset18 as op

    # ONNXScript promotes these lists to INT64 tensors while tracing/evaluating;
    # its operator annotations describe the tensors, not the accepted literals.
    indices = [cast(INT64, [index]) for index in range(5)]
    input_shape = op.Shape(self)
    batch = op.Slice(input_shape, indices[0], indices[1])
    channels = op.Slice(input_shape, indices[1], indices[2])
    height = op.Slice(input_shape, indices[2], indices[3])
    width = op.Slice(input_shape, indices[3], indices[4])
    # value_ints fixes the dtype, but Constant's return annotation is generic.
    factor = cast(INT64, op.Constant(value_ints=[downscale_factor]))
    output_h = op.Div(height, factor)
    output_w = op.Div(width, factor)

    expanded_shape = op.Concat(
        batch,
        channels,
        output_h,
        factor,
        output_w,
        factor,
        axis=0,
    )
    expanded = op.Reshape(self, expanded_shape)
    transposed = op.Transpose(expanded, perm=PIXEL_UNSHUFFLE_TRANSPOSE_PERMUTATION)

    output_channels = op.Mul(channels, op.Mul(factor, factor))
    output_shape = op.Concat(batch, output_channels, output_h, output_w, axis=0)
    return op.Reshape(transposed, output_shape)


def _pixel_unshuffle_translation_table(torch: Any) -> dict[Any, Any]:
    """Return custom ONNX translations required by the export contract."""
    return {
        torch.ops.aten.pixel_unshuffle.default: _translate_pixel_unshuffle,
    }


def _validate_channel_major_unshuffle_graph(model: Any) -> None:
    """Reject the incompatible ONNX lowering that caused RGB channel mixing."""
    if any(node.op_type == "SpaceToDepth" for node in model.graph.node):
        raise RuntimeError(
            "ONNX export lowered PyTorch pixel_unshuffle to SpaceToDepth with "
            "incompatible channel ordering"
        )


def _set_export_metadata(model: Any, *, scale: int) -> None:
    import onnx

    properties = {item.key: item.value for item in model.metadata_props}
    properties[EXPORT_CONTRACT_METADATA_KEY] = EXPORT_CONTRACT_METADATA_VALUE
    properties[EXPORT_SCALE_METADATA_KEY] = str(scale)
    properties[PIXEL_UNSHUFFLE_EXPORT_METADATA_KEY] = PIXEL_UNSHUFFLE_EXPORT_METADATA_VALUE
    onnx.helper.set_model_props(model, properties)


def _static_tensor_shape(value: Any) -> list[int]:
    """Return one static ONNX tensor shape or reject dynamic dimensions."""
    dimensions = []
    for dimension in value.type.tensor_type.shape.dim:
        if dimension.dim_param or dimension.dim_value <= 0:
            raise RuntimeError("Exported ONNX graph contains a dynamic tensor shape")
        dimensions.append(int(dimension.dim_value))
    return dimensions


def _validate_exported_graph_contract(
    model: Any,
    *,
    input_h: int,
    input_w: int,
    scale: int,
) -> None:
    """Require every full-size graph to preserve the scale inferred by the probe."""
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise RuntimeError("Exported ONNX graph must have exactly one input and one output")
    input_shape = _static_tensor_shape(model.graph.input[0])
    output_shape = _static_tensor_shape(model.graph.output[0])
    expected_input = [1, 3, input_h, input_w]
    if input_shape != expected_input:
        raise RuntimeError(f"Exported ONNX input shape must be {expected_input}, got {input_shape}")
    observed_scale = infer_upscale_scale(input_shape, output_shape)
    if observed_scale != scale:
        raise RuntimeError(f"Exported ONNX scale changed from probe {scale}x to {observed_scale}x")


def export_onnx(
    model: Any,
    input_h: int,
    input_w: int,
    output_path: str,
    *,
    scale: int,
    quiet: bool = False,
) -> None:
    """Export model to ONNX with fixed input size.

    Args:
        model: Loaded image upscaler.
        input_h: Input height in pixels.
        input_w: Input width in pixels.
        output_path: Path to save .onnx file.
        scale: Uniform spatial scale inferred from the source-model probe.
        quiet: Suppress progress from both trtvideo and the PyTorch exporter.
    """
    import onnx
    import torch

    replaced = freeze_reparameterized_convs(model)
    if not quiet:
        if replaced:
            print(f"  Reparameterized {replaced} mutable convolution blocks")
        print("  Pixel-unshuffle: channel-major ONNX translation registered")
        print(
            f"  Export: input {input_w}x{input_h} -> "
            f"output {input_w * scale}x{input_h * scale} ({scale}x)"
        )
        print(f"  File: {Path(output_path).name}")

    dummy_input = torch.randn(1, 3, input_h, input_w, dtype=torch.float32)
    onnx_program = torch.onnx.export(
        model,
        (dummy_input,),
        f=None,
        opset_version=18,
        input_names=["input"],
        output_names=["output"],
        dynamo=True,
        verbose=False if quiet else None,
        custom_translation_table=_pixel_unshuffle_translation_table(torch),
        # Fixed dimensions — no dynamic_axes
        # This gives TensorRT maximum optimization freedom
    )
    if onnx_program is None:
        raise RuntimeError("PyTorch ONNX exporter did not return an ONNXProgram")

    model_proto = onnx_program.model_proto
    _validate_channel_major_unshuffle_graph(model_proto)
    _validate_exported_graph_contract(
        model_proto,
        input_h=input_h,
        input_w=input_w,
        scale=scale,
    )
    _set_export_metadata(model_proto, scale=scale)
    onnx.save(model_proto, output_path, convert_attribute=True)

    if not quiet:
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  Done: {size_mb:.1f} MB")


def run_export_conformance(model: Any, output_dir: Path, *, quiet: bool = False) -> dict[str, Any]:
    """Compare the source model with a small ONNX graph from the same exporter."""
    import onnxruntime
    import torch

    torch.set_num_threads(1)
    probe = deterministic_probe(torch)
    with torch.inference_mode():
        reference = model(probe).detach().to(device="cpu", dtype=torch.float32)
    scale = infer_upscale_scale(list(probe.shape), list(reference.shape))

    with tempfile.TemporaryDirectory(prefix=".export-probe-", dir=output_dir) as temporary:
        probe_path = Path(temporary) / "probe.onnx"
        export_onnx(
            model,
            EXPORT_PROBE_HEIGHT,
            EXPORT_PROBE_WIDTH,
            str(probe_path),
            scale=scale,
            quiet=quiet,
        )
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        session = onnxruntime.InferenceSession(
            str(probe_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise RuntimeError(f"Expected one ONNX probe input, got {len(inputs)}")
        outputs = session.run(
            None,
            {inputs[0].name: probe.numpy()},
        )
    if len(outputs) != 1:
        raise RuntimeError(f"Expected one ONNX probe output, got {len(outputs)}")
    candidate = torch.from_numpy(outputs[0])
    return {
        "probe": probe,
        "output_shape": list(reference.shape),
        "scale": scale,
        "metrics": compare_outputs(reference, candidate, torch),
    }


def export_filename_for_target(model_name: str, target: TargetSpec) -> str:
    """Return a deterministic filename for a parsed target resolution."""
    return f"{model_name}_{target['name']}.onnx"


def build_parser(*, prog: str = "export-onnx") -> argparse.ArgumentParser:
    """Create the exporter CLI parser."""
    parser = argparse.ArgumentParser(
        prog=prog, description="Export a Spandrel-supported image upscaler to static ONNX"
    )
    parser.add_argument(
        "--model-path",
        "--model_path",
        type=str,
        default="RealESRGAN_x2plus.pth",
        help="Path to .pth weights file",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=str,
        default="./models/onnx",
        help="Output directory for ONNX files",
    )
    parser.add_argument(
        "--name",
        default="realesrgan_x2plus",
        help="Output model basename (default: realesrgan_x2plus)",
    )
    parser.add_argument(
        "--conformance-report",
        type=Path,
        help="Evidence path (default: OUTPUT_DIR/NAME.export-conformance.json)",
    )
    parser.add_argument(
        "--size",
        action="append",
        default=[],
        help="Target input size WIDTHxHEIGHT. Can be repeated. Default: 1280x720 and 1920x1080.",
    )
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("--verbose", action="store_true", help="Verbose output")
    verbosity.add_argument(
        "--quiet", action="store_true", help="Suppress progress and keep the conformance report"
    )
    return parser


def main(argv: Sequence[str] | None = None, *, prog: str = "export-onnx") -> None:
    parser = build_parser(prog=prog)
    args = parser.parse_args(argv)
    if missing := missing_export_modules():
        parser.exit(
            2,
            f"Missing export dependencies: {', '.join(missing)}. Install trtvideo[export] "
            "with CPU PyTorch or use ghcr.io/egor-fedorov/trtvideo-model-tools.\n",
        )

    try:
        _export(args)
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


def _export(args: argparse.Namespace) -> None:
    source = Path(args.model_path)
    if not source.is_file():
        raise ValueError(f"File {source} not found.")
    name = args.name
    if not name.strip() or name == ".." or PureWindowsPath(name).name != name:
        raise ValueError("--name must be a non-empty basename, not a path")

    output_dir = Path(args.output_dir)
    report_path = args.conformance_report or conformance_report_path(output_dir, name)
    targets = [parse_size(size) for size in args.size] or TARGETS
    outputs = [output_dir / export_filename_for_target(name, target) for target in targets]
    validate_destinations([*outputs, report_path], [source])

    def log(*a, **kw):
        if not args.quiet:
            print(*a, **kw)

    output_dir.mkdir(parents=True, exist_ok=True)
    log("Loading model...")
    source_sha256 = sha256_file(source)
    model = load_model(args.model_path)
    log(f"  Model loaded: {type(model).__name__}")

    log("\n--- Validate source-model export conformance ---")
    conformance = run_export_conformance(model, output_dir, quiet=args.quiet)
    scale = int(conformance["scale"])
    log(f"  Detected model scale: {scale}x")

    with tempfile.TemporaryDirectory(prefix=".trtvideo-export-", dir=output_dir) as directory:
        graphs = {}
        for target, output in zip(targets, outputs, strict=True):
            # Separate roots prevent one size from overwriting another's external weights.
            graph = Path(directory) / target["name"] / output.name
            graph.parent.mkdir()
            log(f"\n--- Export {output.name} ---")
            export_onnx(model, target["h"], target["w"], str(graph), scale=scale, quiet=args.quiet)
            graphs[graph] = inspect_onnx_bundle(graph)

        with locked_directory(output_dir):
            report = build_conformance_report(
                model_name=name,
                weights_path=source,
                probe=conformance["probe"],
                output_shape=conformance["output_shape"],
                metrics=conformance["metrics"],
                graphs=graphs,
            )
            if report["model"]["source_sha256"] != source_sha256:
                raise ValueError("Checkpoint changed during export; rerun export-onnx")
            with stage_onnx_publication(
                graphs, output_dir=output_dir, report=report_path, inputs=[source]
            ) as staged_report:
                write_conformance_report(staged_report, report)
    log(f"Export conformance: valid ({report_path})")

    log("\n=== All ONNX models exported ===")
    log(f"Files in: {args.output_dir}/")


if __name__ == "__main__":
    main()
