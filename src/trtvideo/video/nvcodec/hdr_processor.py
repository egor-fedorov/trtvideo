"""P010/model boundaries and post-encode content-light measurement on the GPU."""

from __future__ import annotations

import ctypes as ct
import math
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from trtvideo.runtime.cleanup import release_after
from trtvideo.video.color import ColorContractError
from trtvideo.video.hdr import HLG, HdrContract
from trtvideo.video.nvcodec.decoder import iter_locked_decode_frames
from trtvideo.video.nvcodec.hdr_kernels import HdrKernels, _checked

if TYPE_CHECKING:
    import cvcuda
    import PyNvVideoCodec as nvc

    from trtvideo.runtime.cvcuda_tensorrt import CvcudaTensorRTRuntime


def check_hdr_hardware(device: int, mode: str, codec: str, width: int, height: int) -> None:
    import PyNvVideoCodec as nvc

    try:
        dec = nvc.GetDecoderCaps(gpuid=device, codec=nvc.cudaVideoCodec.HEVC, bitdepth=10)
        enc = nvc.GetEncoderCaps(gpuid=device, codec=codec)
    except RuntimeError as exc:
        raise ColorContractError(
            f"Cannot query HDR video capabilities on GPU {device}: {exc}"
        ) from exc
    if not dec.get("supported") or not (
        dec["width_min"] <= width <= dec["width_max"]
        and dec["height_min"] <= height <= dec["height_max"]
    ):
        raise ColorContractError(f"GPU {device} cannot decode HEVC Main10 at {width}x{height}")
    if not enc or (mode == "preserve" and not enc.get("support_10bit_encode")):
        raise ColorContractError(f"GPU {device} lacks the required {codec} NVENC profile")


def surface_layout(tensor: cvcuda.Tensor, width: int, height: int, word: int) -> tuple[int, int]:
    interface = tensor.cuda().__cuda_array_interface__
    shape = interface["shape"]
    strides = interface.get("strides")
    if (
        len(shape) not in (2, 3)
        or shape[0] != height * 3 // 2
        or shape[1] < width
        or (len(shape) == 3 and shape[2] != 1)
        or interface["typestr"] not in (("<u2", "=u2") if word == 2 else ("|u1", "<u1"))
    ):
        raise ColorContractError(
            f"Expected a native {word}-byte 4:2:0 surface, got {shape} {interface['typestr']}"
        )
    pitch = strides[0] if strides else shape[1] * word
    if pitch % word or pitch < width * word or (strides and strides[1] != word):
        raise ColorContractError(f"Invalid native surface byte strides: {strides}")
    return int(interface["data"][0]), pitch


class HdrFrameProcessor:
    def __init__(
        self,
        runtime: CvcudaTensorRTRuntime,
        contract: HdrContract,
        gpu: int,
        *,
        source_peak: float = 1000,
    ) -> None:
        import cvcuda

        self.runtime = runtime
        self.contract = contract
        self.gpu = gpu
        self.half_in = int(runtime.input_specs[0].dtype == "fp16")
        self.half_out = int(runtime.output_specs[0].dtype == "fp16")
        self.full = int(not contract.source.limited_range)
        self.top = int(contract.chroma == "topleft")
        self.tonemap = contract.mode == "tonemap"
        self.tone_args: tuple[ct.c_int | ct.c_float, ...] = ()
        if self.tonemap:

            def pq(nits: float) -> float:
                p = math.pow(nits / 10000, 2610 / 16384)
                return math.pow((3424 / 4096 + 2413 / 128 * p) / (1 + 2392 / 128 * p), 2523 / 32)

            source = pq(max(100, source_peak))
            self.tone_args = (
                ct.c_int(contract.source.color_transfer == HLG),
                ct.c_float(source),
                ct.c_float((pq(100) - pq(0)) / (source - pq(0))),
            )
        self.src_ptr = int(runtime.gpu_input.cuda().__cuda_array_interface__["data"][0])
        self.dst_ptr = int(runtime.gpu_output.cuda().__cuda_array_interface__["data"][0])
        self.surface = cvcuda.Tensor(
            (runtime.output_h * 3 // 2, runtime.output_w, 1),
            cvcuda.Type.U8 if self.tonemap else cvcuda.Type.U16,
            layout="HWC",
            rowalign=1,
        )
        self.out_ptr, self.out_pitch = surface_layout(
            self.surface, runtime.output_w, runtime.output_h, 1 if self.tonemap else 2
        )
        # Acquire the CUDA module last, when no fallible surface setup remains.
        self.kernels = HdrKernels(runtime.stream_handle, gpu)

    def wrap_surface(self, raw: nvc.DecodedFrame) -> cvcuda.Tensor:
        import cvcuda
        import PyNvVideoCodec as nvc

        if raw.format != nvc.Pixel_Format.P016:
            raise ColorContractError(f"NVDEC did not deliver native P016/P010: {raw.format}")
        self.kernels.wait_for_decoder(raw.decoder_stream_event)
        return cvcuda.as_tensor(raw)

    def preprocess(self, surface: cvcuda.Tensor) -> cvcuda.Tensor:
        w, h = self.runtime.input_w, self.runtime.input_h
        src, pitch = surface_layout(surface, w, h, 2)
        self.kernels.launch(
            "tonemap_input" if self.tonemap else "p010_input",
            w,
            h,
            ct.c_void_p(src),
            ct.c_void_p(self.src_ptr),
            *(ct.c_int(i) for i in (pitch, w, h, self.half_in, self.full, self.top)),
            *self.tone_args,
        )
        return self.runtime.gpu_input

    def infer(self) -> cvcuda.Tensor:
        return self.runtime.execute()

    def postprocess(self) -> cvcuda.Tensor:
        w, h = self.runtime.output_w, self.runtime.output_h
        self.kernels.launch(
            "bt709_output" if self.tonemap else "p010_output",
            w,
            h,
            ct.c_void_p(self.dst_ptr),
            ct.c_void_p(self.out_ptr),
            *(ct.c_int(i) for i in (self.out_pitch, w, h, self.half_out)),
            *(() if self.tonemap else (ct.c_int(self.full), ct.c_int(self.top))),
        )
        return self.surface

    @contextmanager
    def _finished_frames(self, path: Path) -> Generator[Iterator[nvc.DecodedFrame], None, None]:
        import PyNvVideoCodec as nvc

        dec = nvc.ThreadedDecoder(
            str(path),
            8,
            gpu_id=self.gpu,
            use_device_memory=True,
            output_color_type=nvc.OutputColorType.NATIVE,
        )
        frames = iter_locked_decode_frames(
            dec.get_batch_frames, batch_size=8, release_batch=self.runtime.synchronize
        )

        with release_after(dec.end), release_after(frames.close):
            yield frames

    def measure_light(self, path: Path, expected: int) -> tuple[int, int]:
        from cuda.bindings import driver

        # Decode the actual lossy output. Only two scalar totals ever leave the GPU.
        k = self.kernels
        w, h = self.runtime.output_w, self.runtime.output_h
        (ptr,) = _checked(driver.cuMemAlloc(32), "light allocation")
        with release_after(lambda: _checked(driver.cuMemFree(ptr), "cuMemFree (light totals)")):
            _checked(driver.cuMemsetD8Async(ptr, 0, 32, k.stream), "light reset")
            totals = ct.c_void_p(int(ptr))
            count = 0
            with self._finished_frames(path) as frames:
                for raw in frames:
                    surface = self.wrap_surface(raw)
                    addr, pitch = surface_layout(surface, w, h, 2)
                    k.launch(
                        "light_blocks",
                        w,
                        h,
                        ct.c_void_p(addr),
                        totals,
                        *(
                            ct.c_int(i)
                            for i in (
                                pitch,
                                w,
                                h,
                                self.full,
                                self.top,
                                int(self.contract.source.color_transfer == HLG),
                            )
                        ),
                    )
                    k.launch("light_frame", 1, 1, totals, ct.c_int(w * h))
                    count += 1
            self.runtime.synchronize()
            if count != expected:
                raise ColorContractError(
                    f"Content-light measurement decoded {count}/{expected} frames"
                )
            host = (ct.c_uint64 * 2)()
            _checked(
                driver.cuMemcpyDtoH(ct.addressof(host), int(ptr) + 16, ct.sizeof(host)),
                "light result",
            )
            return int(host[0]), int(host[1])

    def close(self) -> None:
        with release_after(self.kernels.close):
            self.runtime.synchronize()
