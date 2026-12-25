import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from trtvideo.video.color import ColorContractError
from trtvideo.video.nvcodec import kernel_module
from trtvideo.video.nvcodec import sdr_processor as sdr


def tensor(*, dtype="<f4", strides=None):
    buffer = Mock()
    buffer.cuda.return_value.__cuda_array_interface__ = {
        "shape": (1, 3, 6, 8),
        "typestr": dtype,
        "strides": strides,
        "data": (4096, False),
    }
    return buffer


@pytest.mark.parametrize(
    "matrix,limited,dtype_in,dtype_out,stride,width,enabled,expected",
    [
        ("BT709", True, "<f4", "<f4", None, 8, None, True),
        ("BT709", True, "<f2", "<f4", None, 8, None, False),
        ("BT709", True, "<f4", "<f4", None, 8, True, True),
        ("bt709", True, "<f4", "<f4", (0, 192, 32, 4), 8, True, True),
        ("BT709", False, "<f4", "<f4", None, 8, True, False),
        ("BT601", True, "<f4", "<f4", None, 8, True, False),
        ("BT2020", True, "<f4", "<f4", None, 8, True, False),
        ("BT709", True, "<f2", "<f4", None, 8, True, False),
        ("BT709", True, "<f4", "<f2", None, 8, True, False),
        ("BT709", True, "<f4", "<f4", (900, 256, 40, 4), 8, True, False),
        ("BT709", True, "<f4", "<f4", None, 7, True, False),
        ("BT709", True, "<f4", "<f4", None, 8, False, False),
    ],
)
def test_select_before_allocating(
    matrix, limited, dtype_in, dtype_out, stride, width, enabled, expected
):
    rt = SimpleNamespace(
        input_w=width,
        output_w=8,
        input_h=6,
        output_h=6,
        gpu_input=tensor(dtype=dtype_in),
        gpu_output=tensor(dtype=dtype_out, strides=stride),
    )
    with (
        patch.object(sdr, "NvcodecFrameProcessor") as stock,
        patch.object(sdr, "FusedSdrFrameProcessor") as fused,
    ):
        p = sdr.create_sdr_processor(
            rt, gpu=3, color_spec_name=matrix, limited_range=limited, try_fused=enabled
        )
        if expected:
            fused.assert_called_once_with(rt, 3, wait_before_input=False)
            stock.assert_not_called()
            assert p is fused.return_value
        else:
            fused.assert_not_called()
            assert p is stock.return_value


@pytest.mark.parametrize("wait_before_input", [False, True])
def test_fused_wait_is_between_decoder_event_and_input_launch(monkeypatch, wait_before_input):
    calls = Mock()
    runtime = SimpleNamespace(
        input_w=8,
        input_h=6,
        output_w=8,
        output_h=6,
        stream_handle=7,
        gpu_input=tensor(),
        gpu_output=tensor(),
        synchronize=calls.synchronize,
    )
    cv = Mock()
    nv12 = SimpleNamespace(format="nv12", shape=(9, 8), decoder_stream_event=123)
    monkeypatch.setitem(sys.modules, "cvcuda", cv)
    monkeypatch.setitem(
        sys.modules, "PyNvVideoCodec", SimpleNamespace(Pixel_Format=SimpleNamespace(NV12="nv12"))
    )
    with (
        patch.object(sdr, "KernelModule", return_value=calls.kernels),
        patch.object(sdr, "surface_layout", return_value=(8192, 8)),
    ):
        proc = sdr.create_sdr_processor(
            runtime,
            gpu=0,
            color_spec_name="bt709",
            limited_range=True,
            wait_before_input=wait_before_input,
        )
        for _ in range(2):
            proc.preprocess(proc.wrap_surface(nv12))
        assert [c[0] for c in calls.mock_calls] == [
            "kernels.wait_for_decoder",
            *(["synchronize"] if wait_before_input else []),
            "kernels.launch",
        ] * 2
        if wait_before_input:
            calls.synchronize.side_effect = RuntimeError("stream failed")
            with pytest.raises(RuntimeError, match="stream failed"):
                proc.preprocess(proc.wrap_surface(nv12))
            assert calls.kernels.launch.call_count == 2


@pytest.mark.parametrize(
    "failure, fallback",
    [
        (sdr.CompilerUnavailable("missing NVRTC"), True),
        (sdr.CompilerUnavailable("cannot compile", "unsupported-target", "13.2"), True),
        (ColorContractError("kernel syntax error"), False),
        (RuntimeError("out of memory"), False),
    ],
)
def test_only_environmental_failures_fall_back(failure, fallback):
    rt = SimpleNamespace(
        input_w=8, output_w=8, input_h=6, output_h=6, gpu_input=tensor(), gpu_output=tensor()
    )
    with (
        patch.object(sdr, "NvcodecFrameProcessor") as stock,
        patch.object(sdr, "FusedSdrFrameProcessor", side_effect=failure),
    ):
        opts = dict(
            gpu=0,
            limited_range=True,
            color_spec_name="bt709",
            try_fused=True,
            wait_before_input=True,
        )
        if fallback:
            stock.return_value.backend = "cvcuda"
            proc = sdr.create_sdr_processor(rt, **opts)
            assert proc is stock.return_value
            stock.assert_called_once_with(rt, color_spec_name="bt709", limited_range=True)
            assert sdr.sdr_conversion(proc) == {
                "backend": "cvcuda",
                "nvrtc_version": failure.version,
                "fallback_reason": failure.reason,
            }
        else:
            with pytest.raises(type(failure)) as caught:
                sdr.create_sdr_processor(rt, **opts)
            assert caught.value is failure
            stock.assert_not_called()


def test_release_after_failed_async_launch():
    proc = object.__new__(sdr.FusedSdrFrameProcessor)
    proc.runtime = Mock()
    proc.runtime.synchronize.side_effect = RuntimeError("asynchronous launch failed")
    proc.kernels = Mock()
    proc.kernels.close.side_effect = RuntimeError("unload failed")
    with pytest.raises(RuntimeError, match="asynchronous launch failed") as caught:
        proc.close()
    proc.kernels.close.assert_called_once_with()
    assert caught.value.__notes__ == ["Cleanup also failed: unload failed"]


def test_missing_nvrtc_library_is_detected_before_compiling(monkeypatch):
    nv = Mock()
    nv.nvrtcVersion.side_effect = OSError("libnvrtc not found")
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nv))
    with pytest.raises(sdr.CompilerUnavailable, match="libnvrtc not found"):
        kernel_module.compile_module("sdr_bt709.cu", "sm_89", cubin=True)
    nv.nvrtcCreateProgram.assert_not_called()


@pytest.mark.parametrize(
    "status,expected", [(209, sdr.CompilerUnavailable), (2, ColorContractError)]
)
def test_driver_load_uses_selected_device_and_does_not_hide_oom(monkeypatch, status, expected):
    driver = Mock()
    driver.CUresult.CUDA_ERROR_NO_BINARY_FOR_GPU = 209
    driver.cuModuleLoadData.return_value = (status, None)
    runtime = Mock()
    runtime.cudaGetDeviceProperties.return_value = (0, SimpleNamespace(major=8, minor=6))
    monkeypatch.setitem(
        sys.modules, "cuda.bindings", SimpleNamespace(driver=driver, runtime=runtime)
    )
    with (
        patch.object(kernel_module, "compile_module", return_value=(b"cubin", "13.2")) as compile_,
        pytest.raises(expected) as caught,
    ):
        kernel_module.KernelModule(17, 3, "sdr_bt709.cu", cubin=True)
    assert type(caught.value) is expected
    runtime.cudaGetDeviceProperties.assert_called_once_with(3)
    compile_.assert_called_once_with("sdr_bt709.cu", "sm_86", cubin=True)
    driver.cuModuleUnload.assert_not_called()


def test_surface_allocation_failure_precedes_module_acquisition(monkeypatch):
    cv = Mock()
    cv.Tensor.side_effect = RuntimeError("allocation failed")
    monkeypatch.setitem(sys.modules, "cvcuda", cv)
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", Mock())
    with (
        patch.object(sdr, "KernelModule") as acquire,
        pytest.raises(RuntimeError, match="allocation failed"),
    ):
        sdr.FusedSdrFrameProcessor(SimpleNamespace(output_w=8, output_h=6), 0)
    acquire.assert_not_called()
