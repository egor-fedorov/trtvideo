"""Minimal model contracts for single-frame upscale tasks."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

TensorLayout = Literal["nchw"]
TensorDType = Literal["fp32", "fp16"]
PixelFormat = Literal["rgb"]
TensorRange = Literal["0_1"]
TaskType = Literal["upscale"]


@dataclass(frozen=True)
class TensorSpec:
    """Tensor contract used by runtime and pipeline validation."""

    name: str
    layout: TensorLayout
    dtype: TensorDType
    shape: tuple[int, ...]
    pixel_format: PixelFormat
    value_range: TensorRange


@dataclass(frozen=True)
class ModelSpec:
    """Minimal model contract for current SPAN/RealESRGAN-like upscale models."""

    name: str
    task: TaskType
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    scale: int
    temporal: bool = False
    preprocess: str = "uint8_to_float_0_1"
    postprocess: str = "float_0_1_to_uint8"


def static_upscale_scale(
    input_shape: Sequence[int],
    output_shape: Sequence[int],
) -> int:
    """Return the uniform integer scale represented by two RGB NCHW shapes."""
    if len(input_shape) != 4 or len(output_shape) != 4:
        raise ValueError(
            f"Expected rank-4 NCHW tensors, got {list(input_shape)} -> {list(output_shape)}"
        )
    if any(
        not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0
        for dimension in (*input_shape, *output_shape)
    ):
        raise ValueError(
            f"Expected static positive tensor shapes, got {list(input_shape)} -> "
            f"{list(output_shape)}"
        )

    in_n, in_c, in_h, in_w = input_shape
    out_n, out_c, out_h, out_w = output_shape
    if (in_n, in_c, out_n, out_c) != (1, 3, 1, 3):
        raise ValueError(
            "Expected batch-1 RGB input/output tensors, got "
            f"{list(input_shape)} -> {list(output_shape)}"
        )
    if out_h % in_h != 0 or out_w % in_w != 0:
        raise ValueError(
            "Output shape must be an integer spatial scale of the input, got "
            f"{list(input_shape)} -> {list(output_shape)}"
        )
    scale_h = out_h // in_h
    scale_w = out_w // in_w
    if scale_h != scale_w:
        raise ValueError(
            f"Output scale must be uniform, got {scale_w}x horizontally and {scale_h}x vertically"
        )
    return scale_h


def make_upscale_model_spec(
    *,
    name: str,
    input_name: str,
    output_name: str,
    input_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
    input_dtype: TensorDType = "fp32",
    output_dtype: TensorDType = "fp32",
) -> ModelSpec:
    """Create and validate a minimal single-frame upscale model spec."""
    scale = static_upscale_scale(input_shape, output_shape)
    return ModelSpec(
        name=name,
        task="upscale",
        inputs=(
            TensorSpec(
                name=input_name,
                layout="nchw",
                dtype=input_dtype,
                shape=input_shape,
                pixel_format="rgb",
                value_range="0_1",
            ),
        ),
        outputs=(
            TensorSpec(
                name=output_name,
                layout="nchw",
                dtype=output_dtype,
                shape=output_shape,
                pixel_format="rgb",
                value_range="0_1",
            ),
        ),
        scale=scale,
    )
