"""Lazy NVRTC compilation and CUDA driver launches for the P010 operators."""

from __future__ import annotations

import ctypes as ct
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from functools import cache
from importlib.resources import files
from typing import TYPE_CHECKING

from trtvideo.video.color import ColorContractError

if TYPE_CHECKING:
    from cuda.bindings import driver, nvrtc


def _checked[*Values](result: tuple[int, *Values], what: str) -> tuple[*Values]:
    code = result[0]
    if code:
        raise ColorContractError(f"HDR GPU operation {what} failed (status {code})")
    return result[1:]


@contextmanager
def release_after(release: Callable[[], object]) -> Generator[None, None, None]:
    """Report cleanup errors without hiding an earlier GPU or compiler failure."""
    try:
        yield
    except BaseException as error:
        try:
            release()
        except Exception as cleanup_error:
            error.add_note(f"HDR cleanup also failed: {cleanup_error}")
        raise
    else:
        release()


def _compile_error(program: nvrtc.nvrtcProgram, status: int, arch: str) -> ColorContractError:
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
        f"NVRTC {version} could not compile P010 kernels for {arch} (status {status}): {detail}"
    )


@cache
def _ptx(major: int, minor: int) -> bytes:
    from cuda.bindings import nvrtc as nv

    source = files(__package__).joinpath("p010.cu").read_bytes()
    (program,) = _checked(
        nv.nvrtcCreateProgram(source, b"p010.cu", 0, [], []), "nvrtcCreateProgram"
    )
    with release_after(lambda: _checked(nv.nvrtcDestroyProgram(program), "nvrtcDestroyProgram")):
        arch = f"compute_{major}{minor}"
        options = [f"--gpu-architecture={arch}".encode(), b"--std=c++17"]
        (status,) = nv.nvrtcCompileProgram(program, len(options), options)
        if int(status):
            raise _compile_error(program, int(status), arch)
        (length,) = _checked(nv.nvrtcGetPTXSize(program), "nvrtcGetPTXSize")
        data = bytearray(length)
        _checked(nv.nvrtcGetPTX(program, data), "nvrtcGetPTX")
        return bytes(data)


class HdrKernels:
    def __init__(self, stream: int, device: int) -> None:
        from cuda.bindings import driver, runtime

        self.stream = driver.CUstream(stream)
        self.functions: dict[str, driver.CUfunction] = {}
        (props,) = _checked(runtime.cudaGetDeviceProperties(device), "cudaGetDeviceProperties")
        try:
            ptx = _ptx(props.major, props.minor)
        except (ImportError, OSError, RuntimeError) as exc:
            raise ColorContractError(f"HDR requires a working NVRTC compiler: {exc}") from exc
        self.module: driver.CUmodule | None
        (self.module,) = _checked(driver.cuModuleLoadData(ptx), "cuModuleLoadData")

    def launch(
        self, name: str, width: int, height: int, *values: ct.c_void_p | ct.c_int | ct.c_float
    ) -> None:
        from cuda.bindings import driver

        if self.module is None:
            raise ColorContractError("HDR kernel module is closed")
        if name not in self.functions:
            (self.functions[name],) = _checked(
                driver.cuModuleGetFunction(self.module, name.encode()),
                f"cuModuleGetFunction({name})",
            )
        params = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
        block = 1 if name == "light_frame" else 16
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

        if self.module is not None:
            _checked(driver.cuModuleUnload(self.module), "cuModuleUnload")
            self.module = None
            self.functions.clear()
