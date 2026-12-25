from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from trtvideo.cli import doctor as cli
from trtvideo.cli.doctor import render_report
from trtvideo.diagnostics import doctor
from trtvideo.diagnostics.doctor import (
    CheckResult,
    DoctorReport,
    check_cuda,
    check_cvcuda,
    check_disk,
    check_driver,
    check_driver_library,
    check_environment,
    check_hdr,
    check_media_tool,
    check_pynvvideocodec,
)


class _FakeCudaRuntime:
    class cudaError_t:
        cudaSuccess = 0

    @staticmethod
    def cudaGetDeviceCount() -> tuple[int, int]:
        return 0, 1

    @staticmethod
    def cudaSetDevice(device_id: int) -> tuple[int]:
        assert device_id == 0
        return (0,)

    @staticmethod
    def cudaGetDeviceProperties(device_id: int) -> tuple[int, SimpleNamespace]:
        assert device_id == 0
        return 0, SimpleNamespace(name=b"Test GPU\0ignored")

    @staticmethod
    def cudaRuntimeGetVersion() -> tuple[int, int]:
        return 0, 13020

    @staticmethod
    def cudaDriverGetVersion() -> tuple[int, int]:
        return 0, 13010

    @staticmethod
    def cudaMemGetInfo() -> tuple[int, int, int]:
        return 0, 8 * 1024**3, 24 * 1024**3


def test_cuda_check_reports_gpu_versions_and_vram() -> None:
    def importer(name: str) -> object:
        assert name == "cuda.bindings.runtime"
        return _FakeCudaRuntime

    gpu, cuda, vram = check_cuda(0, importer=importer)

    assert gpu == CheckResult("GPU", True, "device 0: Test GPU")
    assert cuda == CheckResult("CUDA", True, "runtime 13.2, driver API 13.1")
    assert vram == CheckResult("VRAM", True, "8.00 GiB free of 24.00 GiB")


def test_cuda_check_rejects_unavailable_gpu() -> None:
    results = check_cuda(1, importer=lambda _name: _FakeCudaRuntime)

    assert all(not result.passed for result in results)
    assert all("GPU 1 is unavailable" in result.detail for result in results)


@pytest.mark.parametrize(
    ("operation", "failed"),
    [
        ("cudaGetDeviceCount", {"GPU", "CUDA", "VRAM"}),
        ("cudaSetDevice", {"GPU", "CUDA", "VRAM"}),
        ("cudaGetDeviceProperties", {"GPU"}),
        ("cudaRuntimeGetVersion", {"CUDA"}),
        ("cudaDriverGetVersion", {"CUDA"}),
        ("cudaMemGetInfo", {"VRAM"}),
    ],
)
def test_cuda_failure_is_scoped_to_its_dependents(monkeypatch, operation, failed):
    monkeypatch.setattr(_FakeCudaRuntime, operation, staticmethod(lambda *_: (999,)))
    results = check_cuda(0, importer=lambda _: _FakeCudaRuntime)
    assert [r.component for r in results] == ["GPU", "CUDA", "VRAM"]
    assert {r.component for r in results if not r.passed} == failed
    assert {r.detail for r in results if not r.passed} == {f"{operation} failed: 999"}
    assert not DoctorReport(results).ready


def test_cuda_binding_import_failure_is_reported_for_all_cuda_checks():
    def unavailable(_):
        raise ImportError("CUDA bindings not installed")

    results = check_cuda(0, importer=unavailable)
    assert results == tuple(
        CheckResult(c, False, "CUDA bindings not installed") for c in ("GPU", "CUDA", "VRAM")
    )


def test_docker_marker_avoids_daemon_probe(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    marker = tmp_path / ".dockerenv"
    marker.touch()

    result = check_environment(marker=marker)

    assert result == CheckResult("Docker", True, "container detected")


def test_native_environment_does_not_require_a_docker_daemon(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.delenv("TRTVIDEO_IMAGE_VARIANT", raising=False)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    result = check_environment(marker=tmp_path / "absent")
    assert result.component == "Native" and result.passed
    assert not check_media_tool("ffprobe").passed


@pytest.mark.parametrize("free", [0, 1024**3])
def test_disk_checks_nearest_existing_directory_without_creating_output(
    tmp_path, monkeypatch, free
):
    parent = tmp_path / "mount"
    parent.mkdir()
    usage_paths = []

    def usage(path):
        usage_paths.append(path)
        return SimpleNamespace(free=free, total=2 * 1024**3)

    monkeypatch.setattr(doctor, "disk_usage", usage)
    result = check_disk(parent / "a" / "b" / "report")

    assert result.passed == (free > 0) and result.detail.endswith(f"at {parent}")
    assert usage_paths == [parent]
    assert not (parent / "a").exists()


@pytest.mark.parametrize("denied", [os.W_OK, os.X_OK])
def test_disk_requires_write_and_search_permission(tmp_path, monkeypatch, denied):
    monkeypatch.setattr(os, "access", lambda path, mode: path != tmp_path or not mode & denied)
    result = check_disk(tmp_path / "a" / "b" / "report")
    assert not result.passed and "not writable" in result.detail and str(tmp_path) in result.detail


def test_disk_does_not_skip_a_broken_directory_link(tmp_path):
    link = tmp_path / "broken"
    link.symlink_to(tmp_path / "absent", target_is_directory=True)
    result = check_disk(link / "new" / "report")
    assert not result.passed and "not a directory" in result.detail and str(link) in result.detail


@pytest.mark.parametrize("container", [False, True])
def test_doctor_rejects_an_unsupported_platform(tmp_path, monkeypatch, container):
    monkeypatch.delenv("TRTVIDEO_IMAGE_VARIANT", raising=False)
    marker = tmp_path / "container"
    if container:
        marker.touch()
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    result = check_environment(marker=marker)
    assert not result.passed and "requires Linux x86_64" in result.detail
    assert result.component == ("Docker" if container else "Native")


def test_hdr_driver_and_compiler_checks_are_independent():
    modules = {
        "cuda.bindings.driver": SimpleNamespace(cuInit=lambda flags: (42,)),
        "cuda.bindings.nvrtc": SimpleNamespace(nvrtcVersion=lambda: (0, 13, 5)),
    }
    driver, compiler = check_hdr(importer=modules.__getitem__)
    assert not driver.passed and "cuInit failed: 42" in driver.detail
    assert compiler == CheckResult("NVRTC", True, "13.5")
    modules["cuda.bindings.driver"] = SimpleNamespace(cuInit=lambda flags: (0,))
    modules["cuda.bindings.nvrtc"] = SimpleNamespace(nvrtcVersion=lambda: (9, 0, 0))
    driver, compiler = check_hdr(importer=modules.__getitem__)
    assert driver.passed and not compiler.passed and "nvrtcVersion failed" in compiler.detail


@pytest.fixture
def ready_runtime(monkeypatch):
    passed = CheckResult("test component", True, "ok")
    for name in (
        "check_environment",
        "check_media_tool",
        "check_driver",
        "check_tensorrt",
        "check_driver_library",
        "check_pynvvideocodec",
        "check_cvcuda",
        "check_disk",
    ):
        monkeypatch.setattr(doctor, name, lambda *args, **kwargs: passed)
    monkeypatch.setattr(doctor, "check_cuda", lambda _: (passed, passed, passed))


@pytest.mark.parametrize(
    ("flags", "encoder", "formats", "expected"),
    [
        ([], "libx264", "yuv420p", 0),
        ([], "libx264", None, 1),
        (["--hdr", "tonemap"], "libx264", "yuv420p", 0),
        (["--hdr", "tonemap"], "libx264", "yuv420p10le", 1),
        (["--hdr"], "libx265", "yuv420p yuv420p10le", 0),
        (["--hdr", "preserve"], "libx265", None, 1),
        (["--hdr", "preserve"], "libx265", "yuv420p yuv422p10le", 1),
    ],
)
def test_doctor_checks_only_the_required_ffmpeg_format(
    monkeypatch, capsys, ready_runtime, flags, encoder, formats, expected
):
    queries = []

    def run(command, **kwargs):
        if command[1:] == ["-version"]:
            output = f"{command[0]} version 6.1"
        else:
            assert command[0] == "ffmpeg"
            queries.append(command[-1])
            # FFmpeg can return success even when the requested encoder is missing.
            output = (
                f"Encoder {encoder} [test]:\n    Supported pixel formats: {formats}\n"
                if formats
                else f"Codec '{encoder}' is not recognized by FFmpeg."
            )
        return SimpleNamespace(returncode=0, stdout=output, stderr="")

    monkeypatch.setattr(doctor, "check_media_tool", check_media_tool)
    monkeypatch.setattr(doctor, "which", lambda name: name)
    monkeypatch.setattr(doctor, "run", run)
    monkeypatch.setattr(doctor, "check_hdr", lambda: ())
    monkeypatch.setattr(doctor, "check_hdr_codecs", lambda *_: ())
    assert cli.main(flags) == expected
    assert queries == [f"encoder={encoder}"]
    output = capsys.readouterr().out
    assert f"[{'FAIL' if expected else 'PASS'}] ffmpeg" in output
    assert encoder in output and ("yuv420p10le" if encoder == "libx265" else "yuv420p") in output


@pytest.mark.parametrize("gpu_id", [1, 99])
def test_doctor_allocates_cvcuda_only_on_a_valid_selected_gpu(
    monkeypatch, capsys, ready_runtime, gpu_id
):
    calls = []

    class Runtime(_FakeCudaRuntime):
        @staticmethod
        def cudaGetDeviceCount():
            return 0, 2

        @staticmethod
        def cudaSetDevice(index):
            calls.append(index)
            return (0,)

        @staticmethod
        def cudaGetDeviceProperties(index):
            return 0, SimpleNamespace(name=b"Test GPU")

    modules = {
        "cuda.bindings.runtime": Runtime,
        "cvcuda": SimpleNamespace(
            Stream=object,
            Type=SimpleNamespace(U8=0),
            Tensor=lambda *args, **kwargs: calls.append("tensor") or object(),
        ),
    }
    monkeypatch.setattr(doctor, "check_cuda", lambda i: check_cuda(i, importer=modules.__getitem__))
    monkeypatch.setattr(
        doctor, "check_cvcuda", lambda *args: check_cvcuda(*args, importer=modules.__getitem__)
    )
    assert cli.main(["--gpu-id", str(gpu_id)]) == (0 if gpu_id == 1 else 1)
    output = capsys.readouterr().out
    if gpu_id == 1:
        assert "[PASS] CV-CUDA" in output and calls == [1, 1, "tensor"]
    else:
        assert "[FAIL] CV-CUDA" in output and "GPU 99 is unavailable" in output
        assert "[PASS] CV-CUDA" not in output and not calls


def test_hdr_prerequisites_are_only_required_when_requested(
    tmp_path, monkeypatch, capsys, ready_runtime
):
    monkeypatch.setattr(doctor, "check_hdr_codecs", lambda *_: ())
    calls = []

    def missing_compiler(name):
        calls.append(name)
        if name == "cuda.bindings.driver":
            return SimpleNamespace(cuInit=lambda _: (0,))
        raise OSError("NVRTC shared library missing")

    monkeypatch.setattr(doctor, "check_hdr", lambda: check_hdr(importer=missing_compiler))
    args = ["--disk-path", str(tmp_path)]
    assert cli.main(args) == 0
    assert calls == [] and "NVRTC" not in capsys.readouterr().out
    assert cli.main([*args, "--hdr"]) == 1
    assert "NVRTC shared library missing" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("flags", "decode", "caps", "codec", "expected"),
    [
        ([], False, {}, None, 0),
        (["--hdr"], True, {"support_10bit_encode": 1}, "hevc", 0),
        (["--hdr", "preserve"], False, {"support_10bit_encode": 1}, "hevc", 1),
        (["--hdr", "preserve"], True, {"support_10bit_encode": 0}, "hevc", 1),
        (["--hdr", "tonemap"], True, {"support_10bit_encode": 0}, "h264", 0),
        (["--hdr", "tonemap"], True, {}, "h264", 1),
    ],
)
def test_cli_checks_profiles_on_selected_gpu(
    tmp_path, monkeypatch, capsys, ready_runtime, flags, decode, caps, codec, expected
):
    calls = []

    def decoder_caps(**kwargs):
        calls.append(kwargs)
        return {"supported": decode}

    def encoder_caps(**kwargs):
        calls.append(kwargs)
        return caps

    monkeypatch.setitem(
        sys.modules,
        "PyNvVideoCodec",
        SimpleNamespace(
            cudaVideoCodec=SimpleNamespace(HEVC=8),
            GetDecoderCaps=decoder_caps,
            GetEncoderCaps=encoder_caps,
        ),
    )
    monkeypatch.setattr(doctor, "check_hdr", lambda: ())
    assert cli.main(["--disk-path", str(tmp_path), "--gpu-id", "2", *flags]) == expected
    output = capsys.readouterr().out
    if codec is None:
        assert not calls and "Main10" not in output
    else:
        assert calls == [{"gpuid": 2, "codec": 8, "bitdepth": 10}, {"gpuid": 2, "codec": codec}]
        assert ("[PASS] HEVC Main10 NVDEC" if decode else "[FAIL] HEVC Main10 NVDEC") in output
        encoder = "HEVC Main10 NVENC" if codec == "hevc" else "H.264 8-bit NVENC"
        supported = bool(caps.get("support_10bit_encode") if codec == "hevc" else caps)
        assert f"[{'PASS' if supported else 'FAIL'}] {encoder}" in output


def test_driver_version_comes_from_nvidia_smi() -> None:
    completed = SimpleNamespace(returncode=0, stdout="595.84\n", stderr="")

    result = check_driver(0, command_runner=lambda *_args, **_kwargs: completed)

    assert result == CheckResult("Driver", True, "595.84")


def test_driver_reports_invalid_gpu_and_distinguishes_missing_nvidia_smi():
    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi not found")

    completed = SimpleNamespace(returncode=6, stdout="Invalid device ordinal\n", stderr="")
    invalid = check_driver(99, command_runner=lambda *args, **kwargs: completed)
    absent = check_driver(0, command_runner=missing)
    assert not invalid.passed and "GPU 99" in invalid.detail and "Invalid device" in invalid.detail
    assert not absent.passed and "nvidia-smi" in absent.detail


def test_video_driver_library_requires_public_symbol() -> None:
    result = check_driver_library(
        "NVENC",
        "libnvidia-encode.so.1",
        "NvEncodeAPICreateInstance",
        loader=lambda _name: SimpleNamespace(NvEncodeAPICreateInstance=object()),
    )

    assert result.passed


@pytest.mark.parametrize(
    "missing",
    [
        None,
        "ThreadedDecoder",
        "CreateEncoder",
        "CreateDemuxer",
        "CreateDecoder",
        "PacketData",
        "OutputColorType",
    ],
)
def test_pynvvideocodec_requires_both_decoder_paths(missing) -> None:
    module = SimpleNamespace(
        ThreadedDecoder=object,
        CreateEncoder=object,
        CreateDemuxer=object,
        CreateDecoder=object,
        PacketData=object,
        OutputColorType=SimpleNamespace(NATIVE=0),
        __version__="2.2.4",
    )
    if missing:
        delattr(module, missing)

    result = check_pynvvideocodec(importer=lambda _name: module)

    if missing:
        assert not result.passed and missing in result.detail
    else:
        assert result == CheckResult("PyNvVideoCodec", True, "2.2.4")


def test_report_is_nonzero_ready_only_when_all_checks_pass() -> None:
    report = DoctorReport(
        checks=(
            CheckResult("CUDA", True, "13.2"),
            CheckResult("NVENC", False, "library missing"),
        )
    )

    output = render_report(report)

    assert not report.ready
    assert "[PASS] CUDA" in output
    assert "[FAIL] NVENC" in output
    assert output.endswith("Not ready: 1 required check failed.")
