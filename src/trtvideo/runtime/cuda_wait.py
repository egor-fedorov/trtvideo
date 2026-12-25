"""Opt-in scheduling for the processing CLI's CUDA primary context."""

from trtvideo.runtime.cuda_result import checked_values
from trtvideo.runtime.errors import EngineError


def enable_blocking_wait(gpu_id: int) -> None:
    """Set only the scheduling bits, never reset or reconfigure a live context."""
    try:
        from cuda.bindings import driver

        checked_values(driver.cuInit(0), "cuInit")
        (device,) = checked_values(driver.cuDeviceGet(gpu_id), "cuDeviceGet")
        flags, active = checked_values(
            driver.cuDevicePrimaryCtxGetState(device), "cuDevicePrimaryCtxGetState"
        )
        mask = driver.CUctx_flags.CU_CTX_SCHED_MASK
        blocking = driver.CUctx_flags.CU_CTX_SCHED_BLOCKING_SYNC
        if flags & mask == blocking:
            return
        if active:
            raise RuntimeError("CUDA primary context is already active; start a fresh process")
        checked_values(
            driver.cuDevicePrimaryCtxSetFlags(device, (flags & ~mask) | blocking),
            "cuDevicePrimaryCtxSetFlags",
        )
    except (ImportError, OSError, RuntimeError) as exc:
        raise EngineError(f"Cannot enable --cuda-wait blocking on GPU {gpu_id}: {exc}") from exc
