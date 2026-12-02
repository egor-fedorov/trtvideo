"""Small CUDA Runtime API adapters used without importing PyTorch."""

from __future__ import annotations

from contextlib import suppress
from ctypes import string_at
from typing import Protocol, runtime_checkable
from uuid import UUID

import cuda.bindings.runtime as cudart

from trtvideo.runtime.build_device import BuildDevice
from trtvideo.runtime.cuda_result import checked_values, decode_device_name


def set_device(device_id: int) -> None:
    """Select and initialize the CUDA device for the current host thread."""
    checked_values(cudart.cudaSetDevice(device_id), "cudaSetDevice")


def device_name(device_id: int) -> str:
    """Return the name reported by the selected CUDA device."""
    (properties,) = checked_values(
        cudart.cudaGetDeviceProperties(device_id),
        "cudaGetDeviceProperties",
    )
    return decode_device_name(properties.name)


def build_device_identity(device_id: int, trt_version: str) -> BuildDevice:
    (props,) = checked_values(cudart.cudaGetDeviceProperties(device_id), "cudaGetDeviceProperties")
    (runtime_version,) = checked_values(cudart.cudaRuntimeGetVersion(), "cudaRuntimeGetVersion")
    # A UUID is 16 binary bytes, not a NUL-terminated CUDA string.
    uuid = props.uuid
    return BuildDevice(
        f"GPU-{UUID(bytes=string_at(uuid.getPtr(), 16))}",
        decode_device_name(props.name),
        f"{props.major}.{props.minor}",
        int(runtime_version),
        trt_version,
    )


@runtime_checkable
class StreamHandle(Protocol):
    @property
    def handle(self) -> int: ...


def _stream_handle(stream: int | StreamHandle) -> int:
    if isinstance(stream, int):
        return stream
    if isinstance(stream, StreamHandle):
        return int(stream.handle)
    raise TypeError(f"Unsupported CUDA stream object: {type(stream)!r}")


class CudaEvent:
    """CUDA timing event with the subset used by ProfileCollector."""

    def __init__(self) -> None:
        (self._event,) = checked_values(cudart.cudaEventCreate(), "cudaEventCreate")
        self._closed = False

    def record(self, stream: int | StreamHandle) -> None:
        """Record this event on the supplied CUDA stream."""
        checked_values(
            cudart.cudaEventRecord(self._event, _stream_handle(stream)),
            "cudaEventRecord",
        )

    def elapsed_time(self, end_event: CudaEvent) -> float:
        """Return elapsed milliseconds from this event to end_event."""
        (milliseconds,) = checked_values(
            cudart.cudaEventElapsedTime(self._event, end_event._event),
            "cudaEventElapsedTime",
        )
        return float(milliseconds)

    def close(self) -> None:
        """Release the CUDA event."""
        if self._closed:
            return
        checked_values(cudart.cudaEventDestroy(self._event), "cudaEventDestroy")
        self._closed = True

    def __del__(self) -> None:
        if getattr(self, "_closed", True):
            return
        with suppress(Exception):
            self.close()
