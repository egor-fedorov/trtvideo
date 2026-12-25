import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trtvideo.runtime.cuda_wait import enable_blocking_wait
from trtvideo.runtime.errors import EngineError


@pytest.fixture
def driver(monkeypatch):
    driver = Mock()
    driver.CUctx_flags = SimpleNamespace(CU_CTX_SCHED_MASK=7, CU_CTX_SCHED_BLOCKING_SYNC=4)
    driver.cuInit.return_value = (0,)
    driver.cuDeviceGet.return_value = (0, "selected")
    driver.cuDevicePrimaryCtxGetState.return_value = (0, 0x19, 0)
    driver.cuDevicePrimaryCtxSetFlags.return_value = (0,)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    return driver


def test_only_selected_devices_scheduling_bits_are_changed(driver):
    enable_blocking_wait(2)
    driver.cuInit.assert_called_once_with(0)
    driver.cuDeviceGet.assert_called_once_with(2)
    driver.cuDevicePrimaryCtxGetState.assert_called_once_with("selected")
    driver.cuDevicePrimaryCtxSetFlags.assert_called_once_with("selected", 0x1C)


def test_already_blocking_context_needs_no_change(driver):
    driver.cuDevicePrimaryCtxGetState.return_value = (0, 0x0C, 1)
    enable_blocking_wait(0)
    driver.cuDevicePrimaryCtxSetFlags.assert_not_called()


def test_active_nonblocking_context_is_not_mutated(driver):
    driver.cuDevicePrimaryCtxGetState.return_value = (0, 8, 1)
    with pytest.raises(EngineError, match="already active"):
        enable_blocking_wait(1)
    driver.cuDevicePrimaryCtxSetFlags.assert_not_called()
    driver.cuDevicePrimaryCtxReset.assert_not_called()


@pytest.mark.parametrize(
    "operation",
    ["cuInit", "cuDeviceGet", "cuDevicePrimaryCtxGetState", "cuDevicePrimaryCtxSetFlags"],
)
def test_driver_failure_is_not_a_silent_fallback(driver, operation):
    getattr(driver, operation).return_value = (100,)
    with pytest.raises(EngineError, match=rf"--cuda-wait blocking on GPU 1: {operation} failed"):
        enable_blocking_wait(1)
