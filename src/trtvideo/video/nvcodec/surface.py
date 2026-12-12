"""Zero-copy CUDA Array Interface views for NVDEC surfaces."""

from __future__ import annotations

from typing import TYPE_CHECKING

from trtvideo.runtime.buffers import CudaArrayInterface, CudaBufferProvider
from trtvideo.video.color import ColorContractError

if TYPE_CHECKING:
    from PyNvVideoCodec import DecodedFrame, Pixel_Format


def check_nv12_frame(frame: DecodedFrame, nv12: Pixel_Format, width: int, height: int) -> None:
    """Check NVDEC's logical dimensions separately from the tensor's byte pitch."""
    if frame.format != nv12:
        raise ColorContractError(f"Expected native NV12 from NVDEC, got {frame.format}")
    if frame.shape[:2] != (height * 3 // 2, width):
        raise ColorContractError(
            f"Expected NV12 for {width}x{height}, got decoded shape {frame.shape}"
        )


class CudaArrayView:
    """Keep a CUDA buffer owner alive while exposing a different tensor view."""

    def __init__(self, interface: CudaArrayInterface, owner: object) -> None:
        self.__cuda_array_interface__ = interface
        self.owner = owner


def nv12_nhwc_view(source: CudaBufferProvider, *, height: int, width: int) -> CudaArrayView:
    """Expose a possibly pitch-padded NV12 surface as a cropped NHWC tensor."""
    cuda_buffer = source.cuda()
    interface = cuda_buffer.__cuda_array_interface__
    ptr, pitch = _layout(interface, width, height, 1)
    expected_rows = height * 3 // 2

    return CudaArrayView(
        {
            "version": 3,
            "shape": (1, expected_rows, width, 1),
            "typestr": interface["typestr"],
            "data": (ptr, False),
            "strides": (pitch * expected_rows, pitch, 1, 1),
        },
        owner=(source, cuda_buffer),
    )


def nv12_plane_views(
    source: CudaBufferProvider,
    *,
    height: int,
    width: int,
) -> tuple[CudaArrayView, CudaArrayView]:
    """Expose the Y and interleaved UV rows of an NHWC NV12 tensor."""
    cuda_buffer = source.cuda()
    interface = cuda_buffer.__cuda_array_interface__
    shape = tuple(int(value) for value in interface["shape"])
    expected_shape = (1, height * 3 // 2, width, 1)
    if shape != expected_shape:
        raise ValueError(f"Expected NV12 NHWC shape {expected_shape}, got {shape}")

    typestr = str(interface["typestr"])
    if not typestr.endswith("u1"):
        raise ValueError(f"Expected uint8 NV12 tensor, got {typestr}")

    strides = interface.get("strides")
    if strides is None:
        sample_stride = height * 3 // 2 * width
        row_stride = width
        pixel_stride = 1
        channel_stride = 1
    else:
        sample_stride, row_stride, pixel_stride, channel_stride = (int(value) for value in strides)

    pointer = int(interface["data"][0])
    owner = (source, cuda_buffer)

    def plane(rows: int, offset: int) -> CudaArrayView:
        return CudaArrayView(
            {
                "version": 3,
                "shape": (1, rows, width, 1),
                "typestr": typestr,
                "data": (pointer + offset, False),
                "strides": (
                    sample_stride,
                    row_stride,
                    pixel_stride,
                    channel_stride,
                ),
            },
            owner=owner,
        )

    return plane(height, 0), plane(height // 2, height * row_stride)


def surface_layout(
    tensor: CudaBufferProvider, width: int, height: int, word: int
) -> tuple[int, int]:
    return _layout(tensor.cuda().__cuda_array_interface__, width, height, word)


def _layout(interface: CudaArrayInterface, width: int, height: int, word: int) -> tuple[int, int]:
    shape = interface["shape"]
    strides = interface.get("strides")
    if strides is not None and len(strides) != len(shape):
        raise ColorContractError(f"Invalid native surface byte strides: {strides}")
    if word == 1 and len(shape) == 4 and shape[0] == 1:
        shape = shape[1:]
        strides = strides[1:] if strides else None
    if (
        len(shape) not in (2, 3)
        or width % 2
        or height % 2
        # Both SDR paths find UV at height * pitch. Extra rows are ambiguous.
        or shape[0] != height * 3 // 2
        or shape[1] < width
        or (len(shape) == 3 and shape[2] != 1)
        or interface["typestr"] not in (("<u2", "=u2") if word == 2 else ("|u1", "<u1"))
    ):
        raise ColorContractError(
            f"Expected a native {word}-byte 4:2:0 surface for {width}x{height}, "
            f"got {shape} {interface['typestr']}"
        )
    pitch = strides[0] if strides else shape[1] * word
    if pitch % word or pitch < shape[1] * word or (strides and strides[1] != word):
        raise ColorContractError(f"Invalid native surface byte strides: {strides}")
    return int(interface["data"][0]), pitch
