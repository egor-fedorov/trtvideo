"""Shared constraints for ONNX preparation and video compatibility planning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trtvideo.models.export_conformance import EXPORT_SCALE_METADATA_KEY
from trtvideo.models.onnx_bundle import OnnxBundleError

_SUPPORTED_ONNX_IO_TYPES = {1, 10}  # TensorProto.FLOAT and TensorProto.FLOAT16.
Shape = tuple[int | str | None, ...]


@dataclass(frozen=True)
class OnnxContract:
    """Planning-relevant ONNX tensor shape facts."""

    input_name: str
    input_shape: Shape
    output_shape: Shape
    scale: int | None
    output_name: str

    @property
    def dynamic(self) -> bool:
        return any(not isinstance(dim, int) for dim in (*self.input_shape, *self.output_shape))

    def resolve(
        self,
        *,
        scale: int | None,
        size: tuple[int, int] | None,
        defaults: tuple[int, int],
    ) -> tuple[int, int, int]:
        """Resolve width, height and scale without overriding fixed or shared dimensions."""
        if scale is not None and scale <= 0:
            raise OnnxBundleError("--scale must be a positive integer")
        if scale is not None and self.scale is not None and scale != self.scale:
            raise OnnxBundleError(
                f"--scale {scale} conflicts with the ONNX contract ({self.scale}x)"
            )
        factor = self.scale or scale
        if size is not None:
            width, height = size
            if any(
                isinstance(dim, int) and dim != requested
                for dim, requested in zip(self.input_shape[2:], (height, width), strict=True)
            ):
                raise OnnxBundleError(
                    f"Requested size {width}x{height} does not match ONNX input {self.input_shape}"
                )
            if factor is None:
                factor = _infer_scale((1, 3, height, width), self.output_shape, None)
        if factor is None:
            raise OnnxBundleError("Dynamic ONNX scale cannot be inferred; pass --scale explicitly")

        def axis(index: int, requested: int | None) -> int | None:
            fixed = self.input_shape[index]
            source = fixed if isinstance(fixed, int) else requested
            result = self.output_shape[index]
            if isinstance(result, int):
                if result % factor or (source is not None and source * factor != result):
                    raise OnnxBundleError(
                        f"Input size does not match ONNX output {self.output_shape} at {factor}x"
                    )
                return result // factor
            return source

        w = axis(3, size[0] if size else None)
        h = axis(2, size[1] if size else None)
        # A uniform scale preserves a square constraint on either tensor.
        if any(
            isinstance(shape[2], str) and shape[2] == shape[3]
            for shape in (self.input_shape, self.output_shape)
        ):
            side = w or h or min(defaults)
            w, h = w or side, h or side
        w, h = w or defaults[0], h or defaults[1]

        # Some upscalers reuse H/W labels across tensors. The graph checks the scale.
        for shape, values in (
            (self.input_shape, (1, 3, h, w)),
            (self.output_shape, (1, 3, h * factor, w * factor)),
        ):
            bindings: dict[str, int] = {}
            for dim, value in zip(shape, values, strict=True):
                if isinstance(dim, str) and bindings.setdefault(dim, value) != value:
                    raise OnnxBundleError(
                        f"ONNX dimension {dim!r} must match within a tensor, "
                        f"got both {bindings[dim]} and {value} for {w}x{h} at {factor}x"
                    )
        return w, h, factor


def _infer_scale(
    inputs: Shape,
    outputs: Shape,
    declared: int | None,
) -> int | None:
    inferred: int | None = None
    for source, result in zip(inputs[2:], outputs[2:], strict=True):
        if not isinstance(source, int) or not isinstance(result, int):
            continue
        if result % source:
            raise OnnxBundleError("ONNX output must be an integer spatial scale of the input")
        if inferred is not None and result // source != inferred:
            raise OnnxBundleError("ONNX output scale must be uniform")
        inferred = result // source
    if declared is not None and inferred not in (None, declared):
        raise OnnxBundleError("ONNX shape and scale metadata disagree")
    return inferred or declared


def _onnx_dimension(dimension: Any) -> int | str | None:
    if symbol := getattr(dimension, "dim_param", ""):
        return str(symbol)
    value = int(getattr(dimension, "dim_value", 0))
    return value if value > 0 else None


def _onnx_metadata_scale(metadata: dict[str, str]) -> int | None:
    scale: int | None = None
    for key in (EXPORT_SCALE_METADATA_KEY, "trtvideo.upscale_scale"):
        if key not in metadata:
            continue
        try:
            value = int(metadata[key])
        except ValueError as exc:
            raise OnnxBundleError(f"ONNX {key} metadata is invalid") from exc
        if value <= 0:
            raise OnnxBundleError(f"ONNX {key} metadata must be positive")
        if scale is not None and value != scale:
            raise OnnxBundleError(
                f"ONNX scale metadata keys disagree: "
                f"{EXPORT_SCALE_METADATA_KEY}={scale}, {key}={value}"
            )
        scale = value
    return scale


def read_onnx_contract(path: Path) -> OnnxContract:
    """Inspect one ONNX graph without initializing TensorRT or a GPU."""
    if not path.is_file():
        raise OnnxBundleError(f"ONNX source does not exist: {path}")
    try:
        import onnx
    except ImportError as exc:
        raise OnnxBundleError(
            "ONNX inspection requires the onnx package or a trtvideo image"
        ) from exc
    try:
        model = onnx.load(path, load_external_data=False)
    except Exception as exc:
        raise OnnxBundleError(f"Cannot load ONNX source: {path.name}") from exc
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise OnnxBundleError("ONNX must contain exactly one input and one output")
    input_tensor = model.graph.input[0]
    output_tensor = model.graph.output[0]
    for label, tensor in (("input", input_tensor), ("output", output_tensor)):
        tensor_type = getattr(getattr(tensor, "type", None), "tensor_type", None)
        element_type = int(getattr(tensor_type, "elem_type", 0))
        if element_type not in _SUPPORTED_ONNX_IO_TYPES:
            raise OnnxBundleError(
                f"ONNX {label} must use FP32 or FP16 bindings, got element type {element_type}"
            )
    input_shape = tuple(
        _onnx_dimension(dimension) for dimension in input_tensor.type.tensor_type.shape.dim
    )
    output_shape = tuple(
        _onnx_dimension(dimension) for dimension in output_tensor.type.tensor_type.shape.dim
    )
    if len(input_shape) != 4 or len(output_shape) != 4:
        raise OnnxBundleError("ONNX input and output must both be rank-4 NCHW tensors")
    for label, shape in (("input", input_shape), ("output", output_shape)):
        if (isinstance(shape[0], int) and shape[0] != 1) or (
            isinstance(shape[1], int) and shape[1] != 3
        ):
            raise OnnxBundleError(
                f"ONNX {label} must use batch 1 and three RGB channels, got {shape}"
            )
    metadata_scale = _onnx_metadata_scale({item.key: item.value for item in model.metadata_props})
    return OnnxContract(
        input_name=input_tensor.name,
        output_name=output_tensor.name,
        input_shape=input_shape,
        output_shape=output_shape,
        scale=_infer_scale(input_shape, output_shape, metadata_scale),
    )
