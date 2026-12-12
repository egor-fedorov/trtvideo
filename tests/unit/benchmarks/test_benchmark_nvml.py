from __future__ import annotations

import json
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.scripts.runtime import nvml as nvml_module
from benchmarks.scripts.runtime.nvml import (
    NvmlError,
    NvmlSample,
    NvmlSampler,
    summarize_samples,
)


def sample(
    relative_sec: float,
    power_w: float,
    *,
    memory_mib: float = 100,
    compute_processes: int = 1,
    throttle_reasons: tuple[str, ...] = (),
) -> NvmlSample:
    return NvmlSample(
        relative_sec=relative_sec,
        power_w=power_w,
        memory_used_mib=memory_mib,
        gpu_utilization_percent=80,
        memory_utilization_percent=20,
        temperature_c=60,
        graphics_clock_mhz=1500,
        memory_clock_mhz=7000,
        power_limit_w=250,
        compute_process_count=compute_processes,
        graphics_process_count=0,
        throttle_reasons=throttle_reasons,
    )


def test_summarize_samples_integrates_power_and_peak_memory() -> None:
    samples = [
        sample(0.0, 100, memory_mib=100, compute_processes=0),
        sample(0.5, 200, memory_mib=500),
        sample(1.0, 100, memory_mib=400),
    ]

    result = summarize_samples(samples, wall_time_sec=1.0, frames=100)

    assert result["valid"] is True
    assert result["power"]["energy_j"] == 150
    assert result["power"]["average_w"] == 150
    assert result["power"]["joules_per_frame"] == 1.5
    assert result["memory"]["peak_used_mib"] == 500
    assert result["memory"]["peak_delta_mib"] == 400


def test_summarize_samples_allows_fixed_power_cap() -> None:
    samples = [
        sample(0.0, 100, compute_processes=0),
        sample(0.5, 200),
        sample(1.0, 200, throttle_reasons=("sw_power_cap",)),
    ]

    result = summarize_samples(samples, wall_time_sec=1.0, frames=10)

    assert result["valid"] is True
    assert result["power"]["power_cap_observed"] is True


@pytest.mark.parametrize(
    "field",
    [
        "power_w",
        "memory_used_mib",
        "power_limit_w",
        "gpu_utilization_percent",
        "compute_process_count",
        "graphics_process_count",
        "throttle_reasons",
    ],
)
def test_one_missing_interior_counter_invalidates_window(field):
    readings = [
        sample(0, 100, compute_processes=0),
        sample(0.1, 200),
        replace(sample(0.2, 200), **{field: None}),
        sample(0.3, 100),
    ]
    result = summarize_samples(readings, wall_time_sec=0.3, frames=30)
    assert not result["valid"]
    assert result["power"]["energy_j"] is None
    assert result["memory"]["peak_delta_mib"] is None


@pytest.mark.parametrize(
    "times", [(-0.01, 1, 60.01), (-1, 0.1, 0.2), (0, 0.1, 1), (0, 0.1, 0.1, 0.2)]
)
def test_sampling_requires_real_contiguous_boundaries(times):
    wall = 60 if times[-1] > 1 else 0.2
    result = summarize_samples(
        [sample(t, 100, compute_processes=0) for t in times], wall_time_sec=wall, frames=30
    )
    assert not result["valid"]
    assert result["power"]["energy_j"] is None
    assert result["memory"]["peak_delta_mib"] is None


def test_missing_throttle_mask_is_not_measured_zero(tmp_path):
    nvml = ModuleType("fake_nvml")
    missing = nvml_module.decode_throttle_reasons(nvml, None)
    measured_zero = nvml_module.decode_throttle_reasons(nvml, 0)
    assert missing is None and measured_zero == ()
    readings = [
        replace(sample(0, 100, compute_processes=0), throttle_reasons=missing),
        replace(sample(1, 100), throttle_reasons=measured_zero),
    ]
    result = summarize_samples(readings, wall_time_sec=1, frames=10)
    assert not result["valid"] and any(
        "throttle reasons unavailable" in e for e in result["errors"]
    )
    path = tmp_path / "samples.jsonl"
    nvml_module.write_samples(path, readings)
    assert [json.loads(line)["throttle_reasons"] for line in path.read_text().splitlines()] == [
        None,
        [],
    ]


@pytest.mark.parametrize("times", [[0], [0.5], [0.5, 0.5], [-2, -1], [2, 3]])
def test_integration_endpoints_cannot_supply_missing_measurements(times):
    result = summarize_samples(
        [sample(t, 120, compute_processes=0) for t in times], wall_time_sec=1, frames=10
    )
    assert not result["valid"]
    assert result["power"]["energy_j"] is None
    assert result["sample_interval_observed_ms"] is None


def test_outside_samples_establish_cadence_but_not_in_process_power():
    result = summarize_samples(
        [sample(-0.1, 100, compute_processes=0), sample(1.1, 100)], wall_time_sec=1, frames=10
    )
    assert not result["valid"]
    assert result["sample_count"] == 2
    assert result["sample_interval_observed_ms"] == pytest.approx(1200)
    assert result["power"]["energy_j"] is None
    assert result["power"]["average_w"] is None
    assert result["power"]["joules_per_frame"] is None


@pytest.mark.parametrize("baseline", [[], [replace(sample(-0.1, 100), compute_process_count=None)]])
def test_unverified_baseline_is_not_attributed_to_a_foreign_process(baseline):
    result = summarize_samples(
        [*baseline, sample(0.1, 150), sample(0.7, 180)], wall_time_sec=1, frames=30
    )
    assert not result["valid"]
    assert "NVML pre-start process isolation is unverified" in result["errors"]
    assert not any("Another compute process" in error for error in result["errors"])
    if not baseline:
        assert result["memory"]["peak_delta_mib"] is None


def test_utilization_is_time_weighted_with_no_out_of_window_idle():
    readings = [
        replace(sample(t, 100, compute_processes=0), gpu_utilization_percent=u)
        for t, u in [(-3, 0), (1, 20), (2, 80), (8, 80), (15, 100)]
    ]
    result = summarize_samples(readings, wall_time_sec=10, frames=30, sample_interval_ms=2000)
    assert result["valid"]
    assert result["utilization"] == {"average_gpu_percent": 71, "peak_gpu_percent": 80}


def test_sampler_does_not_read_or_shutdown_while_driver_call_is_active(monkeypatch):
    sampler = NvmlSampler(gpu_id=0)
    worker = Mock()
    worker.is_alive.side_effect = [True, True, False]
    sampler._thread = worker
    driver = Mock()
    sampler._nvml = driver
    sample_now = Mock()
    monkeypatch.setattr(sampler, "sample_now", sample_now)
    with pytest.raises(NvmlError, match="still in progress"):
        sampler.stop()
    with pytest.raises(NvmlError, match="still in progress"):
        sampler.shutdown()
    sample_now.assert_not_called()
    driver.nvmlShutdown.assert_not_called()
    assert sampler._thread is worker
    sampler.shutdown()
    driver.nvmlShutdown.assert_called_once()


def test_summarize_samples_rejects_thermal_throttle() -> None:
    samples = [
        sample(0.0, 100, compute_processes=0),
        sample(1.0, 200, throttle_reasons=("sw_thermal_slowdown",)),
    ]

    result = summarize_samples(samples, wall_time_sec=1.0, frames=10)

    assert result["valid"] is False
    assert any("sw_thermal_slowdown" in error for error in result["errors"])


def test_summarize_samples_rejects_foreign_gpu_processes() -> None:
    samples = [
        sample(0.0, 100, compute_processes=1),
        sample(1.0, 200, compute_processes=2),
    ]

    result = summarize_samples(samples, wall_time_sec=1.0, frames=10)

    assert result["valid"] is False
    assert any("before" in error for error in result["errors"])
    assert any("declared limit" in error for error in result["errors"])


def test_summarize_samples_allows_declared_multiprocess_pipeline() -> None:
    samples = [
        sample(0.0, 100, compute_processes=0),
        sample(0.5, 200, compute_processes=2),
        sample(1.0, 180, compute_processes=2),
    ]

    result = summarize_samples(
        samples,
        wall_time_sec=1.0,
        frames=10,
        max_compute_processes=2,
    )

    assert result["valid"] is True
    assert result["processes"] == {
        "max_compute_count": 2,
        "max_graphics_count": 0,
        "compute_count_limit": 2,
        "graphics_count_limit": 0,
    }


def test_sampler_counts_unique_process_ids() -> None:
    class FakeNvml(ModuleType):
        def nvmlDeviceGetComputeRunningProcesses(self, _handle: object) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(pid=101),
                SimpleNamespace(pid=101),
                SimpleNamespace(pid=202),
            ]

    nvml = FakeNvml("fake_nvml")
    sampler = NvmlSampler(gpu_id=0)
    sampler._nvml = nvml
    sampler._handle = object()

    assert sampler._process_count("nvmlDeviceGetComputeRunningProcesses") == 2


def test_sampler_explains_missing_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_module(_name: str):
        raise ModuleNotFoundError("No module named 'pynvml'")

    monkeypatch.setattr(nvml_module.importlib, "import_module", missing_module)

    with pytest.raises(NvmlError, match="--group benchmark"):
        NvmlSampler(gpu_id=0).initialize()


def test_sampler_requires_one_visible_gpu_and_records_host_index(monkeypatch):
    driver = Mock()
    driver.nvmlDeviceGetCount.return_value = 1
    driver.nvmlDeviceGetMemoryInfo.return_value = None
    driver.nvmlDeviceGetPowerManagementLimit.return_value = None
    driver.nvmlDeviceGetCudaComputeCapability.return_value = None
    monkeypatch.setattr(nvml_module.importlib, "import_module", lambda _: driver)
    monkeypatch.setenv("TRTVIDEO_BENCHMARK_HOST_GPU_ID", "2")
    sampler = NvmlSampler(0)
    assert sampler.initialize()["index"] == 2
    driver.nvmlDeviceGetHandleByIndex.assert_called_once_with(0)
    sampler.shutdown()
    driver.nvmlDeviceGetCount.return_value = 2
    with pytest.raises(NvmlError, match="one visible GPU"):
        NvmlSampler(0).initialize()
    assert driver.nvmlShutdown.call_count == 2
