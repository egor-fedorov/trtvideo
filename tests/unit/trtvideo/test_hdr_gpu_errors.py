"""HDR resource ownership and diagnostics without loading any native libraries."""

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from trtvideo.video.color import ColorContractError
from trtvideo.video.nvcodec import hdr_kernels, hdr_processor, kernel_module


@pytest.fixture
def kernel_bindings(monkeypatch):
    cuda = SimpleNamespace(driver=Mock(), runtime=Mock(), nvrtc=Mock())
    cuda.runtime.cudaGetDeviceProperties.return_value = (0, SimpleNamespace(major=13, minor=0))
    cuda.nvrtc.nvrtcGetSupportedArchs.return_value = (0, [75, 89, 121])
    cuda.driver.cuModuleLoadData.return_value = (0, "module")
    monkeypatch.setitem(sys.modules, "cuda.bindings", cuda)
    return cuda


@pytest.mark.parametrize(
    "major,minor,expected", [(8, 9, "compute_89"), (9, 0, "compute_89"), (13, 0, "compute_121")]
)
def test_hdr_uses_highest_compatible_ptx_target(kernel_bindings, major, minor, expected):
    props = SimpleNamespace(major=major, minor=minor)
    kernel_bindings.runtime.cudaGetDeviceProperties.return_value = (0, props)
    with patch.object(kernel_module, "compile_module", return_value=(b"ptx", "13.5")) as compile_:
        hdr_kernels.HdrKernels(17, 3)
    kernel_bindings.runtime.cudaGetDeviceProperties.assert_called_once_with(3)
    kernel_bindings.nvrtc.nvrtcGetSupportedArchs.assert_called_once_with()
    compile_.assert_called_once_with("p010.cu", expected, cubin=False)
    kernel_bindings.driver.cuModuleLoadData.assert_called_once_with(b"ptx")


def test_sdr_keeps_native_target_on_newer_gpu(kernel_bindings):
    with patch.object(kernel_module, "compile_module", return_value=(b"cubin", "13.5")) as compile_:
        kernel_module.KernelModule(17, 3, "sdr_bt709.cu", cubin=True)
    kernel_bindings.nvrtc.nvrtcGetSupportedArchs.assert_not_called()
    compile_.assert_called_once_with("sdr_bt709.cu", "sm_130", cubin=True)


@pytest.mark.parametrize("supported", [[], [140, 141]])
def test_hdr_rejects_missing_compatible_ptx_target(kernel_bindings, supported):
    kernel_bindings.nvrtc.nvrtcGetSupportedArchs.return_value = (0, supported)
    with (
        patch.object(kernel_module, "compile_module") as compile_,
        pytest.raises(kernel_module.CompilerUnavailable, match="PTX.*compute_130") as exc,
    ):
        hdr_kernels.HdrKernels(17, 3)
    assert exc.value.reason == "unsupported-target"
    compile_.assert_not_called()
    kernel_bindings.driver.cuModuleLoadData.assert_not_called()


def test_hdr_preserves_architecture_query_error(kernel_bindings):
    kernel_bindings.nvrtc.nvrtcGetSupportedArchs.return_value = (3, [])
    with pytest.raises(ColorContractError, match="nvrtcGetSupportedArchs.*status 3") as exc:
        hdr_kernels.HdrKernels(17, 3)
    assert type(exc.value) is ColorContractError
    kernel_bindings.nvrtc.nvrtcCreateProgram.assert_not_called()


def test_hdr_does_not_retry_or_hide_ptx_load_failure(kernel_bindings):
    kernel_bindings.driver.CUresult.CUDA_ERROR_NO_BINARY_FOR_GPU = 209
    kernel_bindings.driver.cuModuleLoadData.return_value = (209, None)
    with (
        patch.object(kernel_module, "compile_module", return_value=(b"ptx", "13.5")) as compile_,
        pytest.raises(ColorContractError, match="cuModuleLoadData.*status 209") as exc,
    ):
        hdr_kernels.HdrKernels(17, 3)
    assert type(exc.value) is ColorContractError
    compile_.assert_called_once_with("p010.cu", "compute_121", cubin=False)
    kernel_bindings.driver.cuModuleLoadData.assert_called_once_with(b"ptx")


@pytest.mark.parametrize("status", [5, 6])
def test_compile_failure_preserves_diagnostics_and_destroy_error(kernel_bindings, status):
    log = b"bad \xff token\0"
    nv = kernel_bindings.nvrtc
    nv.nvrtcResult.NVRTC_ERROR_INVALID_OPTION = 5
    nv.nvrtcVersion.return_value = (0, 14, 2)
    nv.nvrtcCreateProgram.return_value = (0, "prog")
    nv.nvrtcCompileProgram.return_value = (status,)
    nv.nvrtcGetProgramLogSize.return_value = (0, len(log))

    def write_log(_, buffer):
        buffer[:] = log
        return (0,)

    nv.nvrtcGetProgramLog.side_effect = write_log
    nv.nvrtcDestroyProgram.return_value = (9,)
    with pytest.raises(
        ColorContractError, match=rf"NVRTC 14.2.*compute_121.*status {status}.*bad . token"
    ) as exc:
        hdr_kernels.HdrKernels(17, 3)
    assert type(exc.value) is ColorContractError
    assert "\ufffd" in str(exc.value)
    assert "nvrtcDestroyProgram" in exc.value.__notes__[0]
    nv.nvrtcCompileProgram.assert_called_once()
    nv.nvrtcDestroyProgram.assert_called_once_with("prog")
    nv.nvrtcGetPTX.assert_not_called()
    kernel_bindings.driver.cuModuleLoadData.assert_not_called()

    nv.nvrtcGetProgramLogSize.return_value = (2, 0)
    error = kernel_module._compile_error("prog", status, "compute_121", "p010.cu")
    assert f"status {status}" in str(error) and "compiler log unavailable" in str(error)


@pytest.mark.parametrize("fail_alloc,fail_reset", [(True, False), (False, True), (False, False)])
def test_light_buffer_ownership(monkeypatch, fail_alloc, fail_reset):
    driver = Mock()
    ptr = 2**40 + 256
    driver.cuMemAlloc.return_value = (2 if fail_alloc else 0, ptr)
    driver.cuMemsetD8Async.return_value = (4 if fail_reset else 0,)
    driver.cuMemcpyDtoH.return_value = (0,)
    driver.cuMemFree.return_value = (7,)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    proc = object.__new__(hdr_processor.HdrFrameProcessor)
    proc.runtime = Mock(output_w=16, output_h=16)
    proc.kernels = Mock(stream=13)
    with (
        patch.object(proc, "_finished_frames", return_value=nullcontext(iter(()))),
        pytest.raises(ColorContractError) as exc,
    ):
        proc.measure_light(Path("unused"), 0)
    if fail_alloc:
        assert "light allocation" in str(exc.value)
        driver.cuMemFree.assert_not_called()
        return
    driver.cuMemFree.assert_called_once_with(ptr)
    if fail_reset:
        assert "light reset" in str(exc.value)
        assert "cuMemFree" in exc.value.__notes__[0]
    else:
        assert "cuMemFree" in str(exc.value)
        assert driver.cuMemcpyDtoH.call_args.args[1:] == (ptr + 16, 16)


def test_unload_attempted_once_after_sync_failure(monkeypatch):
    driver = Mock()
    driver.cuModuleUnload.return_value = (0,)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    kernels = object.__new__(hdr_kernels.HdrKernels)
    kernels.module = object()
    kernels.functions = {}
    proc = object.__new__(hdr_processor.HdrFrameProcessor)
    proc.runtime = Mock()
    proc.runtime.synchronize.side_effect = RuntimeError("sync failed")
    proc.kernels = kernels
    with pytest.raises(RuntimeError, match="sync failed"):
        proc.close()
    kernels.close()
    driver.cuModuleUnload.assert_called_once()


def test_no_module_acquired_when_surface_setup_fails(monkeypatch):
    cvcuda = Mock()
    cvcuda.Tensor.side_effect = RuntimeError("surface failed")
    monkeypatch.setitem(sys.modules, "cvcuda", cvcuda)
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", Mock())
    model = Mock(input_specs=[Mock()], output_specs=[Mock()], output_h=16, output_w=16)
    model.gpu_input.cuda.return_value.__cuda_array_interface__ = {"data": (1, False)}
    model.gpu_output.cuda.return_value.__cuda_array_interface__ = {"data": (2, False)}
    with (
        patch.object(hdr_processor, "HdrKernels") as acquire,
        pytest.raises(RuntimeError, match="surface failed"),
    ):
        hdr_processor.HdrFrameProcessor(model, Mock(mode="preserve"), 0)
    acquire.assert_not_called()


def test_failed_unload_does_not_reuse_or_unload_a_stale_handle(monkeypatch):
    driver = Mock()
    driver.cuModuleUnload.return_value = (7,)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    k = object.__new__(hdr_kernels.HdrKernels)
    k.module, k.functions = object(), {"light_frame": object()}
    with pytest.raises(ColorContractError, match="cuModuleUnload"):
        k.close()
    assert k.module is None and not k.functions
    k.close()
    driver.cuModuleUnload.assert_called_once()


def test_failed_light_pass_releases_batch_before_ending_the_decoder(monkeypatch):
    calls = Mock()
    nvc = SimpleNamespace(ThreadedDecoder=lambda *a, **k: calls.decoder, OutputColorType=Mock())
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", nvc)
    calls.decoder.get_batch_frames.return_value = [object(), object()]
    proc = object.__new__(hdr_processor.HdrFrameProcessor)
    proc.gpu, proc.runtime = 0, calls.runtime
    with (
        pytest.raises(RuntimeError, match="frame failed"),
        proc._finished_frames(Path("fake")) as frames,
    ):
        next(frames)
        raise RuntimeError("frame failed")
    assert calls.mock_calls == [
        call.decoder.get_batch_frames(8),
        call.runtime.synchronize(),
        call.decoder.end(),
    ]


@pytest.mark.parametrize(
    "event, status, format_ok, expected_error",
    [
        (41, 0, True, None),
        (0, 0, True, None),
        (41, 7, True, "NVDEC event"),
        (0, 7, True, "NVDEC readiness"),
        (41, 0, False, "native P016/P010"),
    ],
)
def test_wrap_hdr_surface_waits_before_exposing_device_memory(
    monkeypatch, event, status, format_ok, expected_error
):
    api = Mock()
    driver = api.driver
    driver.CUevent.side_effect = int
    driver.cuStreamWaitEvent.return_value = driver.cuCtxSynchronize.return_value = (status,)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    raw = SimpleNamespace(format=1 if format_ok else 2, shape=(6, 8), decoder_stream_event=event)
    processor = object.__new__(hdr_processor.HdrFrameProcessor)
    processor.runtime = SimpleNamespace(input_w=8, input_h=4)
    processor._as_tensor = api.cvcuda.as_tensor
    processor._p016 = 1
    processor.kernels = object.__new__(hdr_kernels.HdrKernels)
    processor.kernels.stream = 11

    if expected_error:
        with pytest.raises(ColorContractError, match=expected_error):
            processor.wrap_surface(raw)
    else:
        assert processor.wrap_surface(raw) is api.cvcuda.as_tensor.return_value
    calls = []
    if format_ok:
        if event:
            calls.extend([call.driver.CUevent(event), call.driver.cuStreamWaitEvent(11, event, 0)])
        else:
            calls.append(call.driver.cuCtxSynchronize())
    if not expected_error:
        calls.append(call.cvcuda.as_tensor(raw))
    assert api.mock_calls == calls


@pytest.mark.parametrize("shape", [(6, 10), (6, 6), (9, 8), (3, 8)])
def test_hdr_rejects_wrong_decoded_geometry_before_gpu_access(shape):
    processor = object.__new__(hdr_processor.HdrFrameProcessor)
    processor.runtime = SimpleNamespace(input_w=8, input_h=4)
    processor._p016 = 1
    raw = SimpleNamespace(format=1, shape=shape)
    with pytest.raises(ColorContractError, match="Expected P016/P010 for 8x4"):
        processor.wrap_surface(raw)


def test_light_scan_requires_output_geometry_even_if_input_geometry_matches(monkeypatch):
    driver = Mock()
    driver.cuMemAlloc.return_value = (0, 256)
    driver.cuMemsetD8Async.return_value = driver.cuMemFree.return_value = (0,)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    processor = object.__new__(hdr_processor.HdrFrameProcessor)
    processor.runtime = SimpleNamespace(input_w=8, input_h=4, output_w=16, output_h=8)
    processor._p016 = 1
    processor.kernels = Mock()
    raw = SimpleNamespace(format=1, shape=(6, 8))
    with (
        patch.object(processor, "_finished_frames", return_value=nullcontext(iter([raw]))),
        pytest.raises(ColorContractError, match="Expected P016/P010 for 16x8"),
    ):
        processor.measure_light(Path("encoded.mp4"), 1)
    processor.kernels.wait_for_decoder.assert_not_called()
    driver.cuMemFree.assert_called_once_with(256)


@pytest.mark.parametrize(
    "shape, strides, dtype, word, pitch",
    [
        ((6, 8), None, "<u2", 2, 16),
        ((6, 8, 1), (64, 2, 2), "<u2", 2, 64),
        ((6, 8, 1), (32, 1, 1), "|u1", 1, 32),
        ((6, 8), (17, 2), "<u2", 2, None),
        ((6, 8), (14, 2), "<u2", 2, None),
        ((6, 8), (32, 4), "<u2", 2, None),
        ((4, 8), None, "<u2", 2, None),
        ((6, 8, 2), None, "<u2", 2, None),
        ((6, 8), None, "|u1", 2, None),
    ],
)
def test_hdr_surface_uses_byte_pitch_or_rejects_incompatible_layout(
    shape, strides, dtype, word, pitch
):
    tensor = Mock()
    address = 2**40 + 64
    tensor.cuda.return_value.__cuda_array_interface__ = {
        "shape": shape,
        "strides": strides,
        "typestr": dtype,
        "data": (address, False),
    }
    if pitch is None:
        with pytest.raises(ColorContractError, match="native"):
            hdr_processor.surface_layout(tensor, 8, 4, word)
    else:
        assert hdr_processor.surface_layout(tensor, 8, 4, word) == (address, pitch)
