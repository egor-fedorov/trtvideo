from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from trtvideo.video.nvcodec.frame_processor import NvcodecFrameProcessor


class FakeTensor:
    _next_pointer = 1024

    def __init__(self, shape, dtype, layout, *, pointer=None, strides=None):
        self.shape = shape
        self.dtype = dtype
        self.layout = layout
        self.pointer = pointer if pointer is not None else self._allocate_pointer()
        self.strides = strides

    @classmethod
    def _allocate_pointer(cls):
        pointer = cls._next_pointer
        cls._next_pointer += 4096
        return pointer

    def cuda(self):
        item_size = 1 if self.dtype == "u8" else 2
        return SimpleNamespace(
            __cuda_array_interface__={
                "version": 3,
                "shape": self.shape,
                "typestr": "|u1" if item_size == 1 else "<f2",
                "data": (self.pointer, False),
                "strides": self.strides,
            }
        )

    def reshape(self, shape, layout=None):
        return FakeTensor(shape, self.dtype, layout, pointer=self.pointer)


class FakeCvcuda:
    Type = SimpleNamespace(U8="u8")
    Round = SimpleNamespace(NEAREST="nearest")
    ColorSpec = SimpleNamespace(BT709="bt709")
    ColorConversion = SimpleNamespace(
        YUV2RGB_NV12="nv12-to-rgb",
        RGB2YUV_NV12="rgb-to-nv12",
    )

    def __init__(self):
        self.calls: list[tuple] = []
        self.allocated_shapes: list[tuple] = []

    def Tensor(self, shape, dtype, layout=None, rowalign=0):
        # Test storage is packed. Pitched decoder views supply explicit strides.
        if rowalign not in (0, 1):
            raise NotImplementedError("Explicit padded allocations require the native allocator")
        self.allocated_shapes.append(shape)
        return FakeTensor(shape, dtype, layout)

    def as_tensor(self, buffer, layout=None):
        interface = buffer.__cuda_array_interface__
        return FakeTensor(
            interface["shape"],
            "u8",
            layout,
            pointer=interface["data"][0],
            strides=interface["strides"],
        )

    def advcvtcolor_into(self, dst, src, code, spec, *, stream=None):
        self.calls.append(("advcvtcolor", dst, src, code, spec, stream))
        return dst

    def convertto_into(self, dst, src, scale=1, offset=0, *, round=Round.NEAREST, stream=None):
        self.calls.append(("convertto", dst, src, scale, offset, round, stream))
        return dst

    def reformat_into(self, dst, src, *, stream=None):
        self.calls.append(("reformat", dst, src, stream))
        return dst


class FakeRuntime:
    def __init__(self):
        self.cvcuda = FakeCvcuda()
        self.input_h = 2
        self.input_w = 4
        self.output_h = 4
        self.output_w = 8
        self.input_dtype = "f16"
        self.output_dtype = "f16"
        self.stream = object()
        self.gpu_input = FakeTensor((1, 3, 2, 4), "f16", "NCHW")
        self.gpu_output = FakeTensor((1, 3, 4, 8), "f16", "NCHW")
        self.executions = 0

    def execute(self):
        self.executions += 1
        return self.gpu_output


@pytest.fixture
def runtime(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setitem(sys.modules, "cvcuda", runtime.cvcuda)
    monkeypatch.setitem(
        sys.modules, "PyNvVideoCodec", SimpleNamespace(Pixel_Format=SimpleNamespace(NV12="NV12"))
    )
    return runtime


@pytest.mark.parametrize("shape", [(3, 8), (3, 8, 1)])
def test_frame_processor_wraps_padded_surface_without_copying(runtime, shape) -> None:
    processor = NvcodecFrameProcessor(
        runtime,
        color_spec_name="bt709",
        limited_range=True,
    )
    frame = SimpleNamespace(
        format="NV12",
        shape=(3, 4),
        __cuda_array_interface__={
            "version": 3,
            "shape": shape,
            "typestr": "|u1",
            "data": (16384, False),
            "strides": None,
        },
    )

    wrapped = processor.wrap_surface(frame)

    assert wrapped.pointer == 16384
    assert wrapped.shape == (1, 3, 4, 1)
    assert wrapped.strides == (24, 8, 1, 1)
    assert wrapped.layout == "NHWC"
    assert runtime.cvcuda.calls == []


@pytest.mark.parametrize("shape,fmt", [((3, 8), "NV12"), ((6, 4), "NV12"), ((3, 4), "P016")])
def test_changed_decoder_format_is_rejected_before_wrapping(runtime, shape, fmt):
    processor = NvcodecFrameProcessor(runtime, color_spec_name="bt709", limited_range=True)
    with pytest.raises(ValueError, match="NV12"):
        processor.wrap_surface(SimpleNamespace(format=fmt, shape=shape))
    assert runtime.cvcuda.calls == []


def test_frame_processor_shares_production_preprocess_and_inference(runtime) -> None:
    processor = NvcodecFrameProcessor(
        runtime,
        color_spec_name="bt709",
        limited_range=True,
    )
    nv12_input = FakeTensor((1, 3, 4, 1), "u8", "NHWC")

    model_input = processor.preprocess(nv12_input)
    model_output = processor.infer()
    encoder_input = processor.postprocess()

    assert model_input is runtime.gpu_input
    assert model_output is runtime.gpu_output
    assert runtime.executions == 1
    assert all(call[-1] is runtime.stream for call in runtime.cvcuda.calls)
    assert encoder_input.shape == (6, 8, 1)
    assert sorted(shape for shape in runtime.cvcuda.allocated_shapes if shape[-1] == 1) == [
        (1, 3, 4, 1),
        (1, 6, 8, 1),
        (1, 6, 8, 1),
    ]
    assert [call[0] for call in runtime.cvcuda.calls] == [
        "convertto",
        "convertto",
        "advcvtcolor",
        "convertto",
        "reformat",
        "reformat",
        "convertto",
        "advcvtcolor",
        "convertto",
        "convertto",
    ]
    y_to_full = runtime.cvcuda.calls[0]
    uv_to_full = runtime.cvcuda.calls[1]
    y_to_limited = runtime.cvcuda.calls[8]
    uv_to_limited = runtime.cvcuda.calls[9]
    assert y_to_full[3:5] == pytest.approx((255 / 219, -16 * 255 / 219))
    assert uv_to_full[3:5] == pytest.approx((255 / 224, 128 * (1 - 255 / 224)))
    assert y_to_limited[3:5] == pytest.approx((219 / 255, 16))
    assert uv_to_limited[3:5] == pytest.approx((224 / 255, 128 * (1 - 224 / 255)))


def test_frame_processor_keeps_full_range_nv12_without_range_conversion(runtime) -> None:
    processor = NvcodecFrameProcessor(
        runtime,
        color_spec_name="bt709",
        limited_range=False,
    )
    nv12_input = FakeTensor((1, 3, 4, 1), "u8", "NHWC")

    processor.preprocess(nv12_input)
    encoder_input = processor.postprocess()

    assert [shape for shape in runtime.cvcuda.allocated_shapes if shape[-1] == 1] == [(1, 6, 8, 1)]
    assert runtime.cvcuda.calls[0][2] is nv12_input
    assert encoder_input.pointer == runtime.cvcuda.calls[-1][1].pointer
    assert [call[0] for call in runtime.cvcuda.calls] == [
        "advcvtcolor",
        "convertto",
        "reformat",
        "reformat",
        "convertto",
        "advcvtcolor",
    ]
