"""Static runtime readiness checks for container and native installs."""

from __future__ import annotations

import os
import platform
import sys
from ctypes import CDLL
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from shutil import disk_usage, which
from subprocess import run
from typing import Any

from trtvideo.runtime.cuda_result import checked_values, decode_device_name
from trtvideo.video.hdr import HdrMode
from trtvideo.video.nvcodec.capabilities import require_encoder, require_main10_decoder

_GIB = 1024**3


@dataclass(frozen=True)
class CheckResult:
    """One independently reported environment check."""

    component: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class DoctorReport:
    """Complete static environment readiness report."""

    checks: tuple[CheckResult, ...]

    @property
    def ready(self) -> bool:
        """Return whether every required component passed."""
        return all(check.passed for check in self.checks)


def _error_detail(exc: Exception) -> str:
    detail = " ".join(str(exc).split())
    return detail or type(exc).__name__


def _failed(component: str, exc: Exception) -> CheckResult:
    return CheckResult(component=component, passed=False, detail=_error_detail(exc))


def _cuda_version(value: int) -> str:
    major = value // 1000
    minor = (value % 1000) // 10
    patch = value % 10
    return f"{major}.{minor}.{patch}" if patch else f"{major}.{minor}"


def check_environment(*, marker: Path = Path("/.dockerenv")) -> CheckResult:
    """Describe the execution environment; native processing never contacts Docker."""
    container = marker.exists() or bool(os.environ.get("TRTVIDEO_IMAGE_VARIANT"))
    machine = platform.machine()
    component = "Docker" if container else "Native"
    if sys.platform != "linux" or machine != "x86_64":
        return CheckResult(component, False, f"{sys.platform} {machine} (requires Linux x86_64)")
    return CheckResult(component, True, "container detected" if container else "linux x86_64")


def _ffmpeg_encoder(executable: str, hdr_mode: HdrMode | None) -> str:
    """Check the exact 4:2:0 format used for the container preflight."""
    encoder, pixel_format = (
        ("libx265", "yuv420p10le") if hdr_mode == "preserve" else ("libx264", "yuv420p")
    )
    completed = run(
        [executable, "-hide_banner", "-h", f"encoder={encoder}"],
        capture_output=True,
        text=True,
        check=False,
    )
    # FFmpeg can exit successfully with "Codec ... is not recognized".
    if completed.returncode != 0 or not any(
        line.lstrip().startswith("Supported pixel formats:") and pixel_format in line.split()
        for line in completed.stdout.splitlines()
    ):
        depth = "10-bit" if hdr_mode == "preserve" else "8-bit"
        raise RuntimeError(
            f"Container preflight requires FFmpeg with {encoder} ({depth} {pixel_format})"
        )
    return f"{encoder} ({pixel_format})"


def check_media_tool(name: str, *, hdr_mode: HdrMode | None = None) -> CheckResult:
    executable = which(name)
    if executable is None:
        return CheckResult(name, False, f"install FFmpeg and put {name} on PATH")
    try:
        completed = run([executable, "-version"], capture_output=True, text=True, check=False)
        lines = completed.stdout.splitlines()
        if completed.returncode != 0 or not lines:
            return CheckResult(name, False, completed.stderr.strip() or f"{name} -version failed")
        version = lines[0]
        if name == "ffmpeg":
            version = f"{version}, {_ffmpeg_encoder(executable, hdr_mode)}"
    except (OSError, RuntimeError) as exc:
        return _failed(name, exc)
    return CheckResult(name, True, version)


def check_driver(gpu_id: int, *, command_runner: Any = run) -> CheckResult:
    """Read the host NVIDIA driver version mounted into the container."""
    try:
        completed = command_runner(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
                "-i",
                str(gpu_id),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return CheckResult("Driver", False, "nvidia-smi was not found on PATH")
    except OSError as exc:
        return _failed("Driver", exc)
    if completed.returncode != 0:
        message = completed.stderr.strip() or completed.stdout.strip()
        detail = " ".join(message.split()) or f"exit {completed.returncode}"
        return CheckResult("Driver", False, f"nvidia-smi cannot query GPU {gpu_id}: {detail}")
    versions = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if len(versions) != 1:
        return CheckResult("Driver", False, "nvidia-smi returned no unambiguous driver version")
    return CheckResult("Driver", True, versions[0])


def check_cuda(gpu_id: int, *, importer: Any = import_module) -> tuple[CheckResult, ...]:
    """Require a selected device, then report each CUDA capability independently."""
    try:
        cudart = importer("cuda.bindings.runtime")
        (count,) = checked_values(cudart.cudaGetDeviceCount(), "cudaGetDeviceCount")
        if not 0 <= gpu_id < int(count):
            raise RuntimeError(f"GPU {gpu_id} is unavailable; CUDA reports {count} device(s)")
        checked_values(cudart.cudaSetDevice(gpu_id), "cudaSetDevice")
    except Exception as exc:
        return tuple(_failed(component, exc) for component in ("GPU", "CUDA", "VRAM"))

    try:
        (properties,) = checked_values(
            cudart.cudaGetDeviceProperties(gpu_id), "cudaGetDeviceProperties"
        )
        gpu = CheckResult("GPU", True, f"device {gpu_id}: {decode_device_name(properties.name)}")
    except Exception as exc:
        gpu = _failed("GPU", exc)

    try:
        (runtime_version,) = checked_values(cudart.cudaRuntimeGetVersion(), "cudaRuntimeGetVersion")
        (driver_version,) = checked_values(cudart.cudaDriverGetVersion(), "cudaDriverGetVersion")
        cuda = CheckResult(
            "CUDA",
            True,
            f"runtime {_cuda_version(int(runtime_version))}, "
            f"driver API {_cuda_version(int(driver_version))}",
        )
    except Exception as exc:
        cuda = _failed("CUDA", exc)

    try:
        free_bytes, total_bytes = checked_values(cudart.cudaMemGetInfo(), "cudaMemGetInfo")
        free, total = int(free_bytes), int(total_bytes)
        vram = CheckResult(
            "VRAM", free > 0 and total > 0, f"{free / _GIB:.2f} GiB free of {total / _GIB:.2f} GiB"
        )
    except Exception as exc:
        vram = _failed("VRAM", exc)
    return gpu, cuda, vram


def check_tensorrt(*, importer: Any = import_module) -> CheckResult:
    """Create a TensorRT runtime without loading a model engine."""
    try:
        tensorrt = importer("tensorrt")
        logger = tensorrt.Logger(tensorrt.Logger.ERROR)
        runtime = tensorrt.Runtime(logger)
        if runtime is None:
            raise RuntimeError("TensorRT runtime creation returned null")
    except Exception as exc:
        return _failed("TensorRT", exc)
    version = str(getattr(tensorrt, "__version__", "unknown version"))
    return CheckResult("TensorRT", True, version)


def check_cvcuda(gpu_id: int, *, importer: Any = import_module) -> CheckResult:
    """Create a minimal CV-CUDA stream and tensor on the selected GPU."""
    try:
        cvcuda = importer("cvcuda")
        cudart = importer("cuda.bindings.runtime")
        checked_values(cudart.cudaSetDevice(gpu_id), "cudaSetDevice")
        stream = cvcuda.Stream()
        tensor = cvcuda.Tensor((1, 1, 1, 3), cvcuda.Type.U8, layout="NHWC")
        if stream is None or tensor is None:
            raise RuntimeError("CV-CUDA initialization returned null")
    except Exception as exc:
        return _failed("CV-CUDA", exc)
    version = str(getattr(cvcuda, "__version__", "version unavailable"))
    return CheckResult("CV-CUDA", True, f"{version}; device allocation succeeded")


def check_driver_library(
    component: str,
    soname: str,
    symbol: str,
    *,
    loader: Any = CDLL,
) -> CheckResult:
    """Load an NVIDIA video driver library and resolve its public entry point."""
    try:
        library = loader(soname)
        getattr(library, symbol)
    except (AttributeError, OSError) as exc:
        return _failed(component, exc)
    return CheckResult(component, True, f"{soname}: {symbol} available")


def check_pynvvideocodec(*, importer: Any = import_module) -> CheckResult:
    """Verify the production Python NVDEC/NVENC binding surface."""
    try:
        module = importer("PyNvVideoCodec")
        required = (
            "ThreadedDecoder",
            "CreateDemuxer",
            "CreateDecoder",
            "PacketData",
            "CreateEncoder",
        )
        missing = [name for name in required if not callable(getattr(module, name, None))]
        if not hasattr(getattr(module, "OutputColorType", None), "NATIVE"):
            missing.append("OutputColorType.NATIVE")
        if missing:
            raise RuntimeError(f"missing API: {', '.join(missing)}")
    except Exception as exc:
        return _failed("PyNvVideoCodec", exc)
    version = str(getattr(module, "__version__", "version unavailable"))
    return CheckResult("PyNvVideoCodec", True, version)


def check_disk(path: Path) -> CheckResult:
    """Check the output directory or its nearest existing ancestor without creating it."""
    try:
        probe = path.expanduser().absolute()
        while probe != probe.parent and not probe.exists(follow_symlinks=False):
            probe = probe.parent
        if not probe.is_dir():
            raise RuntimeError(f"not a directory: {probe}")
        resolved = probe.resolve(strict=True)
        if not os.access(resolved, os.W_OK | os.X_OK):
            raise RuntimeError(f"directory is not writable: {resolved}")
        usage = disk_usage(resolved)
        if usage.free <= 0:
            raise RuntimeError(f"no free disk space at {resolved}")
    except (OSError, RuntimeError) as exc:
        return _failed("Disk", exc)
    return CheckResult(
        "Disk",
        True,
        f"{usage.free / _GIB:.2f} GiB free of {usage.total / _GIB:.2f} GiB at {resolved}",
    )


def check_hdr(*, importer: Any = import_module) -> tuple[CheckResult, CheckResult]:
    """Exercise the driver and compiler bindings used by the HDR kernels, without compiling."""
    try:
        driver = importer("cuda.bindings.driver")
        (status,) = driver.cuInit(0)
        if status != 0:
            raise RuntimeError(f"cuInit failed: {status}")
        driver_check = CheckResult("HDR driver", True, "cuInit succeeded")
    except Exception as exc:
        driver_check = _failed("HDR driver", exc)
    try:
        nvrtc = importer("cuda.bindings.nvrtc")
        status, major, minor = nvrtc.nvrtcVersion()
        if status != 0:
            raise RuntimeError(f"nvrtcVersion failed: {status}")
        compiler_check = CheckResult("NVRTC", True, f"{major}.{minor}")
    except Exception as exc:
        compiler_check = _failed("NVRTC", exc)
    return driver_check, compiler_check


def check_hdr_codecs(gpu_id: int, mode: HdrMode, gpu: CheckResult) -> tuple[CheckResult, ...]:
    """Query the two codec profiles independently without starting a codec session."""
    ten_bit = mode == "preserve"
    codec = "hevc" if ten_bit else "h264"
    decoder = "HEVC Main10 NVDEC"
    encoder = "HEVC Main10 NVENC" if ten_bit else "H.264 8-bit NVENC"
    if not gpu.passed:
        return tuple(CheckResult(name, False, gpu.detail) for name in (decoder, encoder))
    try:
        require_main10_decoder(gpu_id)
        dec = CheckResult(decoder, True, f"supported on GPU {gpu_id}")
    except Exception as exc:
        dec = _failed(decoder, exc)
    try:
        require_encoder(gpu_id, codec, ten_bit=ten_bit)
        enc = CheckResult(encoder, True, f"supported on GPU {gpu_id}")
    except Exception as exc:
        enc = _failed(encoder, exc)
    return dec, enc


def run_doctor(*, gpu_id: int, disk_path: Path, hdr_mode: HdrMode | None = None) -> DoctorReport:
    """Run all static production-runtime checks in dependency order."""
    gpu, cuda, vram = check_cuda(gpu_id)
    checks = (
        check_environment(),
        check_media_tool("ffmpeg", hdr_mode=hdr_mode),
        check_media_tool("ffprobe"),
        check_driver(gpu_id),
        gpu,
        cuda,
        check_tensorrt(),
        check_driver_library("NVDEC", "libnvcuvid.so.1", "cuvidCreateDecoder"),
        check_driver_library("NVENC", "libnvidia-encode.so.1", "NvEncodeAPICreateInstance"),
        check_pynvvideocodec(),
        check_cvcuda(gpu_id) if gpu.passed else CheckResult("CV-CUDA", False, gpu.detail),
        *(check_hdr() if hdr_mode else ()),
        *(check_hdr_codecs(gpu_id, hdr_mode, gpu) if hdr_mode else ()),
        vram,
        check_disk(disk_path),
    )
    return DoctorReport(checks=checks)
