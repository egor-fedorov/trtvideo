"""Lazy NVRTC compilation and CUDA driver launches for the P010 operators."""

from __future__ import annotations

import ctypes as ct
from functools import cache
from importlib.resources import files

from trtvideo.video.color import ColorContractError


def _ok(code: int, what: str) -> None:
    if code:
        raise ColorContractError(f"HDR GPU operation {what} failed (status {code})")


@cache
def _ptx(major: int, minor: int) -> bytes:
    from cuda.bindings import nvrtc as nv

    source = files(__package__).joinpath("p010.cu").read_bytes()
    status, program = nv.nvrtcCreateProgram(source, b"p010.cu", 0, [], [])
    _ok(int(status), "nvrtcCreateProgram")
    try:
        options = [f"--gpu-architecture=compute_{major}{minor}".encode(), b"--std=c++17"]
        (status,) = nv.nvrtcCompileProgram(program, len(options), options)
        if int(status):
            _, length = nv.nvrtcGetProgramLogSize(program)
            log = bytes(length)
            nv.nvrtcGetProgramLog(program, log)
            raise ColorContractError(
                f"NVRTC could not compile P010 kernels: {log.rstrip(bytes(1)).decode()}"
            )
        status, length = nv.nvrtcGetPTXSize(program)
        _ok(int(status), "nvrtcGetPTXSize")
        data = bytes(length)
        (status,) = nv.nvrtcGetPTX(program, data)
        _ok(int(status), "nvrtcGetPTX")
        return data
    finally:
        nv.nvrtcDestroyProgram(program)


class HdrKernels:
    def __init__(self, stream: int, device: int):
        from cuda.bindings import runtime

        self.stream = ct.c_void_p(stream)
        self.driver = ct.CDLL("libcuda.so.1")
        self.module = ct.c_void_p()
        self.functions: dict[str, ct.c_void_p] = {}
        status, props = runtime.cudaGetDeviceProperties(device)
        _ok(int(status), "cudaGetDeviceProperties")
        try:
            ptx = _ptx(props.major, props.minor)
        except (ImportError, OSError, RuntimeError) as exc:
            raise ColorContractError(f"HDR requires working CUDA 13 NVRTC: {exc}") from exc
        _ok(self.driver.cuModuleLoadData(ct.byref(self.module), ptx), "cuModuleLoadData")

    def launch(
        self, name: str, width: int, height: int, *values: ct.c_void_p | ct.c_int | ct.c_float
    ) -> None:
        if name not in self.functions:
            func = ct.c_void_p()
            _ok(self.driver.cuModuleGetFunction(ct.byref(func), self.module, name.encode()), name)
            self.functions[name] = func
        params = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
        block = 1 if name == "light_frame" else 16
        _ok(
            self.driver.cuLaunchKernel(
                self.functions[name],
                (width + block - 1) // block,
                (height + block - 1) // block,
                1,
                block,
                block,
                1,
                0,
                self.stream,
                params,
                None,
            ),
            name,
        )

    def wait_for_decoder(self, event: int) -> None:
        if event:
            _ok(self.driver.cuStreamWaitEvent(self.stream, ct.c_void_p(event), 0), "NVDEC event")
        else:
            _ok(self.driver.cuCtxSynchronize(), "NVDEC readiness")

    def close(self) -> None:
        if self.module.value:
            _ok(self.driver.cuModuleUnload(self.module), "cuModuleUnload")
            self.module = ct.c_void_p()
