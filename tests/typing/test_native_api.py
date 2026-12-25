"""Run static probes, never import or execute GPU dependencies."""

import os
import re
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

ROOT = Path(__file__).resolve().parents[2]
HEADER = """\
from typing import Literal, assert_type
import cvcuda
import cuda.bindings.runtime as cudart
from cuda.bindings import driver, nvrtc
import PyNvVideoCodec as nvc
import tensorrt as trt
from trtvideo.runtime.cuda import CudaEvent
from trtvideo.runtime.cuda_result import checked_values
from trtvideo.cli.build_engine import load_timing_cache
from trtvideo.runtime.build_device import BuildDevice
from trtvideo.video.nvcodec.encoder import NvencPacket
from trtvideo.diagnostics.profiling import ProfileCollector, ProfileSummary
from trtvideo.diagnostics.timing import FrameTimings
from benchmarks.scripts.quality.capture_trtvideo import _copy_gpu_tensor_to_host
from numpy.typing import NDArray
import numpy as np
from trtvideo.runtime.cvcuda_tensorrt import CvcudaTensorRTRuntime
from trtvideo.video.nvcodec.frame_processor import NvcodecFrameProcessor
from trtvideo.video.nvcodec.kernel_module import KernelModule, _checked as checked_cuda
from trtvideo.video.nvcodec.hdr_processor import HdrFrameProcessor, surface_layout
from trtvideo.video.nvcodec.sdr_processor import FusedSdrFrameProcessor, create_sdr_processor
from trtvideo.video.nvcodec.surface import check_nv12_frame, nv12_plane_views
from trtvideo.video.hevc_hdr import StaticHdr
from trtvideo.video.output.hdr_track import write_hdr_packet
from trtvideo.video.output.timed_track import TimedVideoTrack

def probe(runtime: CvcudaTensorRTRuntime, processor: NvcodecFrameProcessor,
          fused: FusedSdrFrameProcessor, program: nvrtc.nvrtcProgram,
          decoder: nvc.ThreadedDecoder, encoder: nvc.PyNvEncoder,
          context: trt.IExecutionContext, frame: nvc.DecodedFrame,
          builder: trt.Builder, config: trt.IBuilderConfig, network: trt.INetworkDefinition,
          profile: trt.IOptimizationProfile, parser: trt.OnnxParser,
          device: BuildDevice, cache: trt.ITimingCache, collector: ProfileCollector,
          hdr: HdrFrameProcessor, track: TimedVideoTrack, mux: nvc.FFmpegMuxer) -> None:
"""
VALID = """\
    tensor = runtime.gpu_input
    assert_type(tensor, cvcuda.Tensor)
    assert_type(tensor.cuda().__cuda_array_interface__["data"][0], int)
    assert_type(runtime.execute(), cvcuda.Tensor)
    runtime.synchronize()
    assert_type(processor.wrap_surface(frame), cvcuda.Tensor)
    assert_type(processor.preprocess(tensor), cvcuda.Tensor)
    assert_type(processor.postprocess(), cvcuda.Tensor)
    # A stored ModuleType must not silently turn native callables into Any.
    assert_type(processor._convertto_into(tensor, tensor, stream=runtime.stream), cvcuda.Tensor)
    packed = cvcuda.Tensor((1, 3, 8, 8), cvcuda.Type.F32, layout="NCHW", rowalign=1)
    assert_type(processor._convertto_into(packed, tensor, 1.0, 0.0), cvcuda.Tensor)
    assert_type(processor.buffers.rgb_in_u8, cvcuda.Tensor)
    selected = create_sdr_processor(runtime, gpu=0, color_spec_name="bt709", limited_range=True)
    assert_type(selected, FusedSdrFrameProcessor | NvcodecFrameProcessor)
    assert_type(nvc.Pixel_Format.NV12, Literal[nvc.Pixel_Format.NV12])
    check_nv12_frame(frame, nvc.Pixel_Format.NV12, 8, 8)
    assert_type(fused.wrap_surface(frame), cvcuda.Tensor)
    assert_type(fused.preprocess(tensor), cvcuda.Tensor)
    assert_type(fused.infer(), cvcuda.Tensor)
    assert_type(fused.postprocess(), cvcuda.Tensor)
    assert_type(fused.kernels, KernelModule)
    assert_type(fused.kernels.stream, driver.CUstream)
    assert_type(fused.nvrtc_version, str)
    fused.kernels.wait_for_decoder(frame.decoder_stream_event)
    fused.kernels.launch("sdr_output", 4, 4, *fused.output_args)
    fused.close()
    assert_type(decoder.get_batch_frames(1), list[nvc.DecodedFrame])
    assert_type(frame.getPTS(), int)
    assert_type(encoder.Encode(tensor, nvc.NV_ENC_PIC_PARAMS()), list[NvencPacket])
    assert_type(encoder.EndEncode(), list[NvencPacket])
    assert_type(context.execute_async_v3(runtime.stream_handle), bool)
    y, uv = nv12_plane_views(tensor, height=8, width=8)
    assert_type(cvcuda.as_tensor(y, layout="NHWC"), cvcuda.Tensor)
    assert_type(cvcuda.as_tensor(frame), cvcuda.Tensor)
    assert_type(checked_values(cudart.cudaEventCreate(), "create"), tuple[cudart.cudaEvent_t])
    assert_type(checked_values(cudart.cudaSetDevice(0), "set"), tuple[()])
    event = CudaEvent()
    event.record(runtime.stream)
    assert_type(event.elapsed_time(event), float)
    _, scratch = driver.cuMemAlloc(32)
    assert_type(scratch, driver.CUdeviceptr)
    assert_type(driver.cuInit(0), tuple[driver.CUresult])
    (gpu,) = checked_values(driver.cuDeviceGet(0), "get")
    assert_type(gpu, driver.CUdevice)
    assert_type(checked_values(driver.cuDevicePrimaryCtxGetState(gpu), "state"), tuple[int, int])
    assert_type(driver.cuDevicePrimaryCtxSetFlags(gpu, 4), tuple[driver.CUresult])
    assert_type(driver.cuMemcpyDtoH(0, scratch, 0), tuple[driver.CUresult])
    assert_type(driver.cuMemFree(scratch), tuple[driver.CUresult])
    assert_type(checked_cuda(nvrtc.nvrtcVersion(), "version"), tuple[int, int])
    assert_type(nvrtc.nvrtcGetSupportedArchs(), tuple[nvrtc.nvrtcResult, list[int]])
    assert_type(nvrtc.nvrtcGetCUBINSize(program), tuple[nvrtc.nvrtcResult, int])
    assert_type(nvrtc.nvrtcGetCUBIN(program, bytearray(32)), tuple[nvrtc.nvrtcResult])
    hdr.kernels.wait_for_decoder(frame.decoder_stream_event)
    assert_type(surface_layout(hdr.wrap_surface(frame), 8, 8, 2), tuple[int, int])
    packet = encoder.EndEncode()[0]
    write_hdr_packet(track, StaticHdr(), packet, 0, 1)
    assert_type(mux.Mux(packet["data"], 0, 0, 1, 0, 1, packet["timestamp"]), bool)
    assert_type(builder.create_network(), trt.INetworkDefinition | None)
    assert_type(builder.build_serialized_network(network, config), trt.IHostMemory | None)
    assert_type(config.set_timing_cache(cache, False), bool)
    assert_type(config.add_optimization_profile(profile), int)
    profile.set_shape("input", (1, 3, 8, 8), (1, 3, 8, 8), (1, 3, 8, 8))
    assert_type(parser.parse_from_file("model.onnx"), bool)
    serialized_cache = cache.serialize()
    if serialized_cache is not None:
        assert_type(bytes(serialized_cache), bytes)
    load_timing_cache(config, None, device, fresh=False)
    with collector.capture(runtime.create_timing_event):
        assert_type(collector.events, tuple[CudaEvent, ...])
        collector.commit()
    assert_type(collector.summary(FrameTimings(1)), ProfileSummary)
    assert_type(_copy_gpu_tensor_to_host(tensor), NDArray[np.float16 | np.float32])
"""
# Representative boundaries, not an exhaustive test of each SDK argument.
INVALID = """\
    CudaEvent().record("stream")
    driver.cuMemFree(driver.CUstream(0))
    driver.CUevent(value=0)
    driver.CUstream(value=0)
    driver.cuStreamWaitEvent(driver.CUevent(0), driver.CUevent(0), 0)
    context.set_tensor_address("input", "pointer")
    decoder.get_batch_frames("eight")
    encoder.Encode(123)
    processor.preprocess(b"not a tensor")
    check_nv12_frame(frame, "NV12", 8, 8)
    fused.wrap_surface(runtime.gpu_input)
    fused.preprocess(frame)
    fused.kernels.launch("sdr_input", 4, 4, 123)
    KernelModule(runtime.stream_handle, 0, "sdr_bt709.cu", cubin="yes")
    nvrtc.nvrtcGetSupportedArchs([])
    nvrtc.nvrtcGetCUBINSize(fused.kernels.stream)
    nvrtc.nvrtcGetCUBIN(program, bytes(32))
    runtime.execute({"input": 123})
    nv12_plane_views(123, height=8, width=8)
    config.set_timing_cache(b"cache", False)
    profile.set_shape("input", (1, "three", 8, 8), (1, 3, 8, 8), (1, 3, 8, 8))
    network.get_input(0).name
    parser.parse_from_file(123)
    collector.capture(lambda: 1)
    _copy_gpu_tensor_to_host(123)
    processor._convertto_into(runtime.gpu_input, runtime.gpu_output, stream="not a stream")
    processor._convertto_into(runtime.gpu_input, runtime.gpu_output, 1.0, 0.0, runtime.stream)
    hdr.wrap_surface(runtime.gpu_input)
    hdr.kernels.wait_for_decoder(driver.CUevent(0))
    nvrtc.nvrtcGetPTX(hdr.kernels.stream, bytearray(32))
    write_hdr_packet(track, StaticHdr(), {"data": b"missing timing"}, 0, 1)
    mux.Mux(encoder.EndEncode()[0], 0, 0, 1, 0, 1, 0)
"""


def check(checker: str, path: Path) -> subprocess.CompletedProcess[str]:
    if checker == "mypy":
        command = [
            "mypy",
            "--config-file",
            str(ROOT / "pyproject.toml"),
            "--no-incremental",
            "--follow-imports=silent",
            "--show-error-codes",
            str(path),
        ]
    else:
        command = ["ty", "check", "--project", str(ROOT), "--output-format", "concise", str(path)]
    return subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


@pytest.mark.parametrize("checker", ["mypy", "ty"])
def test_native_api_accepts_typed_production_calls(checker: str, tmp_path: Path) -> None:
    probe = tmp_path / "valid_native_api.py"
    probe.write_text(HEADER + VALID, encoding="utf-8")
    result = check(checker, probe)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("checker", ["mypy", "ty"])
def test_native_api_rejects_every_invalid_call(checker: str, tmp_path: Path) -> None:
    probe = tmp_path / "invalid_native_api.py"
    probe.write_text(HEADER + INVALID, encoding="utf-8")
    result = check(checker, probe)
    diagnostics = result.stdout + result.stderr
    assert result.returncode == 1, diagnostics
    reported_lines = {int(line) for line in re.findall(rf"{probe.name}:(\d+):", diagnostics)}
    expected_lines = set(range(HEADER.count("\n") + 1, (HEADER + INVALID).count("\n") + 1))
    assert reported_lines == expected_lines, diagnostics
    assert "unresolved-import" not in diagnostics
    assert "import-not-found" not in diagnostics


def test_type_only_imports_do_not_require_gpu_libraries() -> None:
    # -S also disables installed native packages in the full-dependency image.
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            dedent("""\
            import sys
            import trtvideo.runtime
            import trtvideo.runtime.buffers
            import trtvideo.video.nvcodec.surface
            import trtvideo.video.nvcodec.frame_processor
            import trtvideo.video.nvcodec.kernel_module
            import trtvideo.video.nvcodec.sdr_processor
            import trtvideo.video.nvcodec.hdr_processor
            from trtvideo.video.nvcodec.encoder import NvencPacket
            import trtvideo.video.output.hdr_track
            import trtvideo.cli.build_engine
            import trtvideo.diagnostics.profiling
            import benchmarks.scripts.quality.capture_trtvideo
            assert not {"cvcuda", "tensorrt", "PyNvVideoCodec", "cuda"}.intersection(sys.modules)
        """),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
