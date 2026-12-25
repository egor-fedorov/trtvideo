"""Lazy NVRTC compilation and stream-ordered CUDA color kernels."""

from __future__ import annotations

import ctypes as ct
from contextlib import suppress
from functools import cache
from importlib.resources import files
from typing import TYPE_CHECKING

from trtvideo.runtime.cleanup import release_after
from trtvideo.video.color import ColorContractError

if TYPE_CHECKING:
    from cuda.bindings import driver, nvrtc


def _checked[*Values](result: tuple[int, *Values], what: str) -> tuple[*Values]:
    code = result[0]
    if code:
        raise ColorContractError(f"GPU operation {what} failed (status {code})")
    return result[1:]


class CompilerUnavailable(ColorContractError):
    """The compiler or target is unavailable on this machine."""

    def __init__(self, message: str, reason: str = "nvrtc-unavailable", version: str | None = None):
        super().__init__(message)
        self.reason = reason
        self.version = version


def _ptx_arch(device_arch: int) -> str:
    try:
        from cuda.bindings import nvrtc as nv

        result = nv.nvrtcGetSupportedArchs()
    except (ImportError, OSError, RuntimeError) as exc:
        raise CompilerUnavailable(f"NVRTC unavailable: {exc}") from exc
    (supported,) = _checked(result, "nvrtcGetSupportedArchs")
    # The driver can JIT PTX for a newer GPU than the compiler knows about.
    target = max((arch for arch in supported if arch <= device_arch), default=None)
    if target is None:
        raise CompilerUnavailable(
            f"No compatible NVRTC PTX target for compute_{device_arch} (supported: {supported})",
            "unsupported-target",
        )
    return f"compute_{target}"


def _compile_error(
    program: nvrtc.nvrtcProgram, status: int, arch: str, source: str
) -> ColorContractError:
    from cuda.bindings import nvrtc as nv

    version = "unknown"
    with suppress(ColorContractError, RuntimeError, OSError):
        major, minor = _checked(nv.nvrtcVersion(), "nvrtcVersion")
        version = f"{major}.{minor}"
    try:
        (length,) = _checked(nv.nvrtcGetProgramLogSize(program), "nvrtcGetProgramLogSize")
        log = bytearray(length)
        _checked(nv.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
        detail = log.rstrip(b"\0").decode(errors="replace") or "empty compiler log"
    except (ColorContractError, RuntimeError, OSError) as exc:
        detail = f"compiler log unavailable: {exc}"
    return ColorContractError(
        f"NVRTC {version} could not compile {source} for {arch} (status {status}): {detail}"
    )


@cache
def compile_module(source: str, arch: str, *, cubin: bool) -> tuple[bytes, str]:
    try:
        from cuda.bindings import nvrtc as nv

        # The bindings open the native compiler library on first use.
        version = nv.nvrtcVersion()
    except (ImportError, OSError, RuntimeError) as exc:
        raise CompilerUnavailable(f"NVRTC unavailable: {exc}") from exc
    major, minor = _checked(version, "nvrtcVersion")
    compiler_version = f"{major}.{minor}"
    source_bytes = files(__package__).joinpath(source).read_bytes()
    (program,) = _checked(
        nv.nvrtcCreateProgram(source_bytes, source.encode(), 0, [], []), "nvrtcCreateProgram"
    )
    with release_after(lambda: _checked(nv.nvrtcDestroyProgram(program), "nvrtcDestroyProgram")):
        options = [f"--gpu-architecture={arch}".encode(), b"--std=c++17"]
        (status,) = nv.nvrtcCompileProgram(program, len(options), options)
        if int(status):
            error = _compile_error(program, int(status), arch, source)
            if cubin and status == nv.nvrtcResult.NVRTC_ERROR_INVALID_OPTION:
                raise CompilerUnavailable(
                    str(error), "unsupported-target", compiler_version
                ) from error
            raise error
        size = nv.nvrtcGetCUBINSize if cubin else nv.nvrtcGetPTXSize
        read = nv.nvrtcGetCUBIN if cubin else nv.nvrtcGetPTX
        (length,) = _checked(size(program), "compiled module size")
        binary = bytearray(length)
        _checked(read(program, binary), "read compiled module")
        return bytes(binary), compiler_version


class KernelModule:
    def __init__(self, stream: int, device: int, source: str, *, cubin: bool) -> None:
        from cuda.bindings import driver, runtime

        self.stream = driver.CUstream(stream)
        self.functions: dict[str, driver.CUfunction] = {}
        (props,) = _checked(runtime.cudaGetDeviceProperties(device), "cudaGetDeviceProperties")
        if cubin:
            arch = f"sm_{props.major}{props.minor}"
        else:
            arch = _ptx_arch(10 * props.major + props.minor)
        image, self.nvrtc_version = compile_module(source, arch, cubin=cubin)
        self.module: driver.CUmodule | None
        result = driver.cuModuleLoadData(image)
        if cubin and result[0] == driver.CUresult.CUDA_ERROR_NO_BINARY_FOR_GPU:
            raise CompilerUnavailable(
                f"Driver cannot load {source} for {arch}", "no-binary-for-gpu", self.nvrtc_version
            )
        (self.module,) = _checked(result, "cuModuleLoadData")

    def launch(
        self,
        name: str,
        width: int,
        height: int,
        *values: ct.c_void_p | ct.c_int | ct.c_float,
        block: int = 16,
    ) -> None:
        from cuda.bindings import driver

        if self.module is None:
            raise ColorContractError("CUDA kernel module is closed")
        if name not in self.functions:
            (self.functions[name],) = _checked(
                driver.cuModuleGetFunction(self.module, name.encode()),
                f"cuModuleGetFunction({name})",
            )
        params = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
        _checked(
            driver.cuLaunchKernel(
                self.functions[name],
                (width + block - 1) // block,
                (height + block - 1) // block,
                1,
                block,
                block,
                1,
                0,
                self.stream,
                ct.addressof(params),
                0,
            ),
            name,
        )

    def wait_for_decoder(self, event: int) -> None:
        from cuda.bindings import driver

        if event:
            _checked(driver.cuStreamWaitEvent(self.stream, driver.CUevent(event), 0), "NVDEC event")
        else:
            _checked(driver.cuCtxSynchronize(), "NVDEC readiness")

    def close(self) -> None:
        from cuda.bindings import driver

        module, self.module = self.module, None
        self.functions.clear()
        if module is not None:
            _checked(driver.cuModuleUnload(module), "cuModuleUnload")
