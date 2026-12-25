"""Select the SDR implementation once, before allocating conversion buffers."""

from __future__ import annotations

import ctypes as ct
from typing import TYPE_CHECKING

from trtvideo.runtime.cleanup import release_after
from trtvideo.video.nvcodec.frame_processor import NvcodecFrameProcessor
from trtvideo.video.nvcodec.kernel_module import CompilerUnavailable, KernelModule
from trtvideo.video.nvcodec.surface import check_nv12_frame, surface_layout

if TYPE_CHECKING:
    import cvcuda
    from PyNvVideoCodec import DecodedFrame

    from trtvideo.runtime.buffers import CudaBufferProvider
    from trtvideo.runtime.cvcuda_tensorrt import CvcudaTensorRTRuntime


FUSED_SDR_DEFAULT = True


def _dense_fp32(tensor: CudaBufferProvider, w: int, h: int) -> bool:
    ai = tensor.cuda().__cuda_array_interface__
    strides = ai.get("strides")
    return (
        ai["typestr"] in ("<f4", "=f4")
        and ai["shape"] == (1, 3, h, w)
        and (strides is None or strides[1:] == (4 * h * w, 4 * w, 4))
    )


class FusedSdrFrameProcessor:
    backend = "fused-bt709-fp32"
    fallback_reason = None

    def __init__(
        self, runtime: CvcudaTensorRTRuntime, gpu: int, *, wait_before_input: bool = False
    ) -> None:
        import cvcuda
        import PyNvVideoCodec as nvc

        self.runtime = runtime
        self._wait_before_input = wait_before_input
        self._as_tensor = cvcuda.as_tensor
        self._nv12 = nvc.Pixel_Format.NV12
        w, h = runtime.output_w, runtime.output_h
        self.surface = cvcuda.Tensor((h * 3 // 2, w, 1), cvcuda.Type.U8, layout="HWC")
        address, pitch = surface_layout(self.surface, w, h, 1)
        self.input_ptr = ct.c_void_p(runtime.gpu_input.cuda().__cuda_array_interface__["data"][0])
        self.output_args = (
            ct.c_void_p(runtime.gpu_output.cuda().__cuda_array_interface__["data"][0]),
            ct.c_void_p(address),
            ct.c_int(pitch),
            ct.c_int(w),
            ct.c_int(h),
        )
        self.kernels = KernelModule(runtime.stream_handle, gpu, "sdr_bt709.cu", cubin=True)

    @property
    def nvrtc_version(self) -> str:
        return self.kernels.nvrtc_version

    def wrap_surface(self, raw_frame: DecodedFrame) -> cvcuda.Tensor:
        check_nv12_frame(raw_frame, self._nv12, self.runtime.input_w, self.runtime.input_h)
        self.kernels.wait_for_decoder(raw_frame.decoder_stream_event)
        return self._as_tensor(raw_frame)

    def preprocess(self, nv12_input: cvcuda.Tensor) -> cvcuda.Tensor:
        if self._wait_before_input:
            # Sleep at a stream wait instead of stalling inside the next TensorRT enqueue.
            self.runtime.synchronize()
        w, h = self.runtime.input_w, self.runtime.input_h
        ptr, pitch = surface_layout(nv12_input, w, h, 1)
        self.kernels.launch(
            "sdr_input",
            w // 2,
            h // 2,
            ct.c_void_p(ptr),
            self.input_ptr,
            ct.c_int(pitch),
            ct.c_int(w),
            ct.c_int(h),
        )
        return self.runtime.gpu_input

    def infer(self) -> cvcuda.Tensor:
        return self.runtime.execute()

    def postprocess(self) -> cvcuda.Tensor:
        self.kernels.launch(
            "sdr_output", self.runtime.output_w // 2, self.runtime.output_h // 2, *self.output_args
        )
        return self.surface

    def close(self) -> None:
        with release_after(self.kernels.close):
            self.runtime.synchronize()


def create_sdr_processor(
    runtime: CvcudaTensorRTRuntime,
    *,
    gpu: int,
    color_spec_name: str,
    limited_range: bool,
    wait_before_input: bool = False,
    try_fused: bool | None = None,
) -> FusedSdrFrameProcessor | NvcodecFrameProcessor:
    version = None
    if not (FUSED_SDR_DEFAULT if try_fused is None else try_fused):
        reason = "disabled"
    elif not limited_range:
        reason = "full-range"
    elif color_spec_name.lower() != "bt709":
        reason = "other-matrix"
    elif not (
        all(
            n > 0 and n % 2 == 0
            for n in (runtime.input_w, runtime.input_h, runtime.output_w, runtime.output_h)
        )
        and _dense_fp32(runtime.gpu_input, runtime.input_w, runtime.input_h)
        and _dense_fp32(runtime.gpu_output, runtime.output_w, runtime.output_h)
    ):
        reason = "incompatible-layout-or-dtype"
    else:
        try:
            return FusedSdrFrameProcessor(runtime, gpu, wait_before_input=wait_before_input)
        except CompilerUnavailable as exc:
            if getattr(exc, "__notes__", ()):
                raise  # A cleanup failure is not an unsupported target.
            reason, version = exc.reason, exc.version
    processor = NvcodecFrameProcessor(
        runtime, color_spec_name=color_spec_name, limited_range=limited_range
    )
    processor.fallback_reason = reason
    processor.nvrtc_version = version
    return processor


def sdr_conversion(
    processor: FusedSdrFrameProcessor | NvcodecFrameProcessor,
) -> dict[str, str | None]:
    return {
        "backend": processor.backend,
        "nvrtc_version": processor.nvrtc_version,
        "fallback_reason": processor.fallback_reason,
    }
