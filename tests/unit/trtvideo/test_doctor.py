from __future__ import annotations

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
        monkeypatch.setattr(doctor, name, lambda *args: passed)
    monkeypatch.setattr(doctor, "check_cuda", lambda _: (passed, passed, passed))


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


def test_video_driver_library_requires_public_symbol() -> None:
    result = check_driver_library(
        "NVENC",
        "libnvidia-encode.so.1",
        "NvEncodeAPICreateInstance",
        loader=lambda _name: SimpleNamespace(NvEncodeAPICreateInstance=object()),
    )

    assert result.passed


def test_pynvvideocodec_requires_production_api() -> None:
    module = SimpleNamespace(ThreadedDecoder=object(), CreateEncoder=object(), __version__="2.1")

    result = check_pynvvideocodec(importer=lambda _name: module)

    assert result == CheckResult("PyNvVideoCodec", True, "2.1")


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
