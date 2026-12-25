"""Interpret CUDA Runtime and Driver results without loading CUDA on the diagnostic host."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

if TYPE_CHECKING:
    from cuda.bindings.driver import CUresult
    from cuda.bindings.runtime import cudaError_t


@overload
def checked_values[*Values](
    result: tuple[cudaError_t | CUresult, *Values], operation: str
) -> tuple[*Values]: ...


@overload
def checked_values(result: cudaError_t, operation: str) -> tuple[()]: ...


def checked_values[*Values](
    result: tuple[cudaError_t | CUresult, *Values] | cudaError_t | tuple[()], operation: str
) -> tuple[*Values] | tuple[()]:
    values = result if isinstance(result, tuple) else (result,)
    if not values:
        raise RuntimeError(f"{operation} returned no status")
    if values[0] != 0:  # cudaSuccess
        raise RuntimeError(f"{operation} failed: {values[0]}")
    return values[1:]


def decode_device_name(name: bytes | str) -> str:
    """Read the NUL-terminated name from cudaDeviceProp."""
    if isinstance(name, bytes):
        return name.partition(b"\0")[0].decode("utf-8", errors="replace")
    return name.partition("\0")[0]
