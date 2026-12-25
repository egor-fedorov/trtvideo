"""External NVML sampling for end-to-end benchmark processes."""

from __future__ import annotations

import importlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any

from benchmarks.scripts.contracts.numbers import is_finite_number, is_integer


class NvmlError(RuntimeError):
    """Raised when required NVML metrics are unavailable."""


@dataclass(frozen=True)
class NvmlSample:
    """One privacy-safe sample relative to the measured process start."""

    relative_sec: float
    power_w: float | None
    memory_used_mib: float | None
    gpu_utilization_percent: int | None
    memory_utilization_percent: int | None
    temperature_c: int | None
    graphics_clock_mhz: int | None
    memory_clock_mhz: int | None
    power_limit_w: float | None
    compute_process_count: int | None
    graphics_process_count: int | None
    throttle_reasons: tuple[str, ...] | None


_NO_INTERIOR_POWER = "No NVML power reading inside the measured process"
_NO_UTILIZATION = "NVML GPU utilization sampling is unavailable"
BOUNDARY_ONLY_ERRORS = frozenset({_NO_INTERIOR_POWER, _NO_UTILIZATION})

_THROTTLE_CONSTANTS = {
    "gpu_idle": "nvmlClocksThrottleReasonGpuIdle",
    "applications_clocks_setting": "nvmlClocksThrottleReasonApplicationsClocksSetting",
    "sw_power_cap": "nvmlClocksThrottleReasonSwPowerCap",
    "hw_slowdown": "nvmlClocksThrottleReasonHwSlowdown",
    "sync_boost": "nvmlClocksThrottleReasonSyncBoost",
    "sw_thermal_slowdown": "nvmlClocksThrottleReasonSwThermalSlowdown",
    "hw_thermal_slowdown": "nvmlClocksThrottleReasonHwThermalSlowdown",
    "hw_power_brake_slowdown": "nvmlClocksThrottleReasonHwPowerBrakeSlowdown",
    "display_clock_setting": "nvmlClocksThrottleReasonDisplayClockSetting",
    "board_limit": "nvmlClocksThrottleReasonBoardLimit",
    "reliability": "nvmlClocksThrottleReasonReliability",
}
INVALID_THROTTLE_REASONS = {
    "hw_slowdown",
    "sw_thermal_slowdown",
    "hw_thermal_slowdown",
    "hw_power_brake_slowdown",
}


def _decode(value: Any) -> str:
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def _safe_call(function, *args, default=None):
    try:
        return function(*args)
    except Exception:
        return default


def decode_throttle_reasons(nvml: ModuleType, mask: int | None) -> tuple[str, ...] | None:
    """Keep unknown bits visible even with older bindings or a newer driver."""
    if mask is None:
        return None
    reasons = []
    remaining = mask
    for name, constant_name in _THROTTLE_CONSTANTS.items():
        constant = getattr(nvml, constant_name, 0)
        if constant and mask & constant:
            reasons.append(name)
            remaining &= ~constant
    if remaining:
        reasons.append(f"unknown_{remaining:#x}")
    return tuple(sorted(reasons))


MAX_GAP_INTERVALS = 5
MAX_TEMPERATURE_C = 125


def sensor_error(nvml: dict[str, Any], power_limit: object) -> str | None:
    """Check summaries against the session, not just the sampler's validity flag."""
    power = nvml.get("power")
    if not (
        isinstance(power, dict)
        and is_finite_number(power_limit)
        and power_limit > 0
        and is_finite_number(power.get("limit_w"))
        and power["limit_w"] == power_limit
        and power.get("power_cap_observed") is ("sw_power_cap" in nvml["throttle_reasons"])
    ):
        return "Inconsistent GPU power limit or cap"
    temperature = nvml.get("temperature")
    if not (
        isinstance(temperature, dict)
        and is_integer(temperature.get("peak_c"))
        and is_integer(temperature.get("start_c"))
        and 0 <= temperature["start_c"] <= temperature["peak_c"] <= MAX_TEMPERATURE_C
    ):
        return "Invalid GPU temperature"
    return None


def valid_sampling_window(
    nvml: Any, interval_ms: object, *, oom_wall_sec: float | None = None
) -> bool:
    """Recheck stored coverage. Only the OOM detector may accept a missed first tick."""
    if not isinstance(nvml, dict) or not is_integer(interval_ms) or interval_ms <= 0:
        return False
    reasons = nvml.get("throttle_reasons")
    gap = nvml.get("max_sample_gap_ms")
    count = nvml.get("sample_count")
    if (
        not isinstance(reasons, list)
        or any(not isinstance(v, str) or v in INVALID_THROTTLE_REASONS for v in reasons)
        or not is_finite_number(gap)
        or not 0 < gap <= MAX_GAP_INTERVALS * interval_ms
        or not is_integer(count)
    ):
        return False
    errors = nvml.get("errors")
    if nvml.get("valid") is True:
        return count >= 3 and errors == [] and not nvml.get("clean_boundaries_only")
    return (
        oom_wall_sec is not None
        and 0 < oom_wall_sec * 1000 < interval_ms
        and nvml.get("valid") is False
        and count == 2
        and nvml.get("clean_boundaries_only") is True
        and isinstance(errors, list)
        and all(isinstance(e, str) for e in errors)
        and set(errors) == BOUNDARY_ONLY_ERRORS
    )


def valid_measured_sampling(
    nvml: Any,
    interval_ms: object,
    wall_time_sec: object,
    *,
    max_compute_processes: object = 1,
    max_graphics_processes: object = 0,
) -> bool:
    """Recheck necessary coverage and isolation conditions for a successful process."""
    if not valid_sampling_window(nvml, interval_ms):
        return False
    # The first and last samples bracket the process. Allow one microsecond for rounding.
    if (
        not is_finite_number(wall_time_sec)
        or wall_time_sec <= 0
        or wall_time_sec * 1000 > (nvml["sample_count"] - 1) * nvml["max_sample_gap_ms"] + 0.001
    ):
        return False
    processes = nvml.get("processes")
    if not isinstance(processes, dict):
        return False
    for kind, allowed in (("compute", max_compute_processes), ("graphics", max_graphics_processes)):
        limit = processes.get(f"{kind}_count_limit")
        observed = processes.get(f"max_{kind}_count")
        if (
            not is_integer(allowed)
            or not is_integer(limit)
            or not is_integer(observed)
            or not 0 <= observed <= limit == allowed
        ):
            return False
    return True


def _complete_sample(sample: NvmlSample) -> bool:
    return (
        is_finite_number(sample.power_w)
        and sample.power_w >= 0
        and is_finite_number(sample.memory_used_mib)
        and sample.memory_used_mib >= 0
        and is_finite_number(sample.power_limit_w)
        and sample.power_limit_w > 0
        and is_integer(sample.gpu_utilization_percent)
        and 0 <= sample.gpu_utilization_percent <= 100
        and is_integer(sample.compute_process_count)
        and sample.compute_process_count >= 0
        and is_integer(sample.graphics_process_count)
        and sample.graphics_process_count >= 0
        and sample.throttle_reasons is not None
    )


def summarize_samples(
    samples: list[NvmlSample],
    *,
    wall_time_sec: float,
    frames: int,
    sample_interval_ms: int = 100,
    max_compute_processes: int = 1,
    max_graphics_processes: int = 0,
) -> dict[str, Any]:
    """Integrate power and summarize external GPU state for one measured process."""
    errors: list[str] = []
    if not is_finite_number(wall_time_sec) or wall_time_sec <= 0:
        errors.append("wall_time_sec must be greater than zero")
    if frames <= 0:
        errors.append("frames must be greater than zero")
    if max_compute_processes < 0 or max_graphics_processes < 0:
        errors.append("GPU process limits cannot be negative")
    if not samples:
        errors.append("NVML sampler produced no samples")
        return {"valid": False, "errors": errors, "sample_count": 0}

    if not is_integer(sample_interval_ms) or sample_interval_ms <= 0:
        errors.append("Invalid NVML sampling interval")
    if not all(is_finite_number(s.relative_sec) for s in samples):
        errors.append("Invalid NVML timestamp")
    if errors:
        return {"valid": False, "errors": errors, "sample_count": len(samples)}

    before_start = [s for s in samples if s.relative_sec <= 0]
    after_end = [s for s in samples if s.relative_sec >= wall_time_sec]
    interior = [s for s in samples if 0 < s.relative_sec < wall_time_sec]
    observed = before_start[-1:] + interior + after_end[:1]
    observed_times = sorted({s.relative_sec for s in observed})
    if any(b.relative_sec <= a.relative_sec for a, b in zip(samples, samples[1:], strict=False)):
        errors.append("NVML timestamps must be strictly increasing")
    if not before_start or not after_end:
        errors.append("NVML samples do not cover the measurement boundaries")
    # Check actual timestamps before clipping integration endpoints to the process.
    max_gap_ms = max(
        (1000 * (b - a) for a, b in zip(observed_times, observed_times[1:], strict=False)),
        default=None,
    )
    if max_gap_ms is not None and max_gap_ms > MAX_GAP_INTERVALS * sample_interval_ms:
        errors.append(f"NVML sample gap exceeds {MAX_GAP_INTERVALS} sampling intervals")
    if not all(_complete_sample(s) for s in observed):
        errors.append("Incomplete or invalid NVML power, memory, utilization or isolation data")
    covered = not errors and bool(interior)
    bounded = [
        replace(s, relative_sec=min(max(0.0, s.relative_sec), wall_time_sec)) for s in observed
    ]

    power_samples = [sample for sample in bounded if sample.power_w is not None]
    memory_samples = [sample for sample in bounded if sample.memory_used_mib is not None]
    if not any(s.power_w is not None for s in interior):
        errors.append(_NO_INTERIOR_POWER)
    energy_j = 0.0
    for previous, current in zip(power_samples, power_samples[1:], strict=False):
        elapsed = current.relative_sec - previous.relative_sec
        if elapsed > 0 and previous.power_w is not None and current.power_w is not None:
            energy_j += elapsed * (previous.power_w + current.power_w) / 2

    baseline = before_start[-1] if before_start else None
    baseline_memory = baseline.memory_used_mib if baseline else None
    if baseline_memory is None:
        errors.append("NVML pre-start memory baseline is unavailable")
    peak_memory = (
        max(
            sample.memory_used_mib
            for sample in memory_samples
            if sample.memory_used_mib is not None
        )
        if covered and memory_samples
        else None
    )
    peak_delta = (
        max(0.0, peak_memory - baseline_memory)
        if peak_memory is not None and baseline_memory is not None
        else None
    )
    if any(sample.throttle_reasons is None for sample in observed):
        errors.append("NVML throttle reasons unavailable during measurement")
    throttle_reasons = sorted(
        {reason for sample in observed for reason in sample.throttle_reasons or ()}
    )
    invalid_throttle = sorted(set(throttle_reasons) & INVALID_THROTTLE_REASONS)
    if invalid_throttle:
        errors.append(f"Invalid throttle reasons observed: {', '.join(invalid_throttle)}")

    if baseline is None or None in (
        baseline.compute_process_count,
        baseline.graphics_process_count,
    ):
        errors.append("NVML pre-start process isolation is unverified")
    if baseline and baseline.compute_process_count not in {None, 0}:
        errors.append("Another compute process was active before the measured process")
    if baseline and baseline.graphics_process_count not in {None, 0}:
        errors.append("A graphics process was active on the benchmark GPU")
    compute_counts = [
        sample.compute_process_count
        for sample in bounded
        if sample.compute_process_count is not None
    ]
    graphics_counts = [
        sample.graphics_process_count
        for sample in bounded
        if sample.graphics_process_count is not None
    ]
    observed_max_compute_processes = max(compute_counts, default=None)
    observed_max_graphics_processes = max(graphics_counts, default=None)
    if not compute_counts:
        errors.append("NVML compute process accounting is unavailable")
    if not graphics_counts:
        errors.append("NVML graphics process accounting is unavailable")
    if (
        observed_max_compute_processes is not None
        and observed_max_compute_processes > max_compute_processes
    ):
        errors.append(
            "Compute process count exceeded declared limit: "
            f"expected at most {max_compute_processes}, got {observed_max_compute_processes}"
        )
    if (
        observed_max_graphics_processes is not None
        and observed_max_graphics_processes > max_graphics_processes
    ):
        errors.append(
            "Graphics process count exceeded declared limit: "
            f"expected at most {max_graphics_processes}, got {observed_max_graphics_processes}"
        )
    power_limits = sorted(
        {sample.power_limit_w for sample in bounded if sample.power_limit_w is not None}
    )
    if not power_limits:
        errors.append("GPU power limit is unavailable")
    if len(power_limits) > 1:
        errors.append("GPU power limit changed during the measured process")

    powers = [sample.power_w for sample in power_samples if sample.power_w is not None]
    temperatures = [sample.temperature_c for sample in bounded if sample.temperature_c is not None]
    gpu_utilizations = [
        (s.relative_sec, s.gpu_utilization_percent)
        for s in interior
        if s.gpu_utilization_percent is not None
    ]
    average_utilization = None
    if gpu_utilizations and wall_time_sec > 0:
        points = [
            (0.0, gpu_utilizations[0][1]),
            *gpu_utilizations,
            (wall_time_sec, gpu_utilizations[-1][1]),
        ]
        average_utilization = (
            sum(
                (t1 - t0) * (u0 + u1) / 2
                for (t0, u0), (t1, u1) in zip(points, points[1:], strict=False)
            )
            / wall_time_sec
        )
    graphics_clocks = [
        sample.graphics_clock_mhz for sample in bounded if sample.graphics_clock_mhz is not None
    ]
    memory_clocks = [
        sample.memory_clock_mhz for sample in bounded if sample.memory_clock_mhz is not None
    ]
    if not temperatures:
        errors.append("NVML temperature sampling is unavailable")
    elif any(not is_integer(t) or not 0 <= t <= MAX_TEMPERATURE_C for t in temperatures):
        errors.append("Invalid GPU temperature")
    if not gpu_utilizations:
        errors.append(_NO_UTILIZATION)
    if not graphics_clocks or not memory_clocks:
        errors.append("NVML clock sampling is unavailable")
    # A CUDA OOM can exit between ticks. Record positive boundary evidence, not a
    # substitute energy estimate. Missing counters or a concurrent fault veto it.
    clean_boundaries_only = (
        bool(before_start and after_end)
        and not interior
        and set(errors) == BOUNDARY_ONLY_ERRORS
        and all(value is not None for sample in observed for value in asdict(sample).values())
    )
    return {
        **({"clean_boundaries_only": True} if clean_boundaries_only else {}),
        "valid": not errors,
        "errors": errors,
        "sample_count": len(observed),
        "max_sample_gap_ms": max_gap_ms,
        "sample_interval_observed_ms": (
            1000 * (observed_times[-1] - observed_times[0]) / (len(observed_times) - 1)
            if len(observed_times) > 1
            else None
        ),
        "power": {
            "average_w": energy_j / wall_time_sec if covered else None,
            "peak_w": max(powers, default=None),
            "energy_j": energy_j if covered else None,
            "joules_per_frame": energy_j / frames if covered else None,
            "power_cap_observed": "sw_power_cap" in throttle_reasons,
            "limit_w": power_limits[0] if len(power_limits) == 1 else None,
        },
        "memory": {
            "baseline_used_mib": baseline_memory,
            "peak_used_mib": peak_memory,
            "peak_delta_mib": peak_delta,
        },
        "utilization": {
            "average_gpu_percent": average_utilization,
            "peak_gpu_percent": max((u for _, u in gpu_utilizations), default=None),
        },
        "temperature": {
            "start_c": temperatures[0] if temperatures else None,
            "peak_c": max(temperatures, default=None),
        },
        "clocks": {
            "graphics_min_mhz": min(graphics_clocks, default=None),
            "graphics_max_mhz": max(graphics_clocks, default=None),
            "memory_min_mhz": min(memory_clocks, default=None),
            "memory_max_mhz": max(memory_clocks, default=None),
        },
        "processes": {
            "max_compute_count": observed_max_compute_processes,
            "max_graphics_count": observed_max_graphics_processes,
            "compute_count_limit": max_compute_processes,
            "graphics_count_limit": max_graphics_processes,
        },
        "throttle_reasons": throttle_reasons,
    }


def write_samples(path: Path, samples: list[NvmlSample]) -> None:
    """Write raw samples as JSON Lines without process or device identifiers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for sample in samples:
            value = asdict(sample)
            json.dump(value, output, sort_keys=True)
            output.write("\n")


class NvmlSampler:
    """Background NVML sampler bound to one visible GPU index."""

    def __init__(self, gpu_id: int, interval_ms: int = 100):
        if interval_ms <= 0:
            raise ValueError("NVML sample interval must be greater than zero")
        self.gpu_id = gpu_id
        self.interval_sec = interval_ms / 1000
        self._nvml: ModuleType | None = None
        self._handle: Any = None
        self._samples: list[NvmlSample] = []
        self._samples_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time = 0.0

    def initialize(self) -> dict[str, Any]:
        """Initialize NVML and return a sanitized static GPU snapshot."""
        try:
            nvml = importlib.import_module("pynvml")
        except ModuleNotFoundError as exc:
            raise NvmlError(
                "nvidia-ml-py is not installed; use --group benchmark in the checkout "
                "or the trtvideo:benchmark Docker image"
            ) from exc
        try:
            host_index = os.environ.get("TRTVIDEO_BENCHMARK_HOST_GPU_ID")
            if host_index is not None and not host_index.isdecimal():
                raise ValueError("TRTVIDEO_BENCHMARK_HOST_GPU_ID must be a non-negative integer")
            reported_index = self.gpu_id if host_index is None else int(host_index)
            nvml.nvmlInit()
            try:
                if host_index is not None and (self.gpu_id != 0 or nvml.nvmlDeviceGetCount() != 1):
                    raise NvmlError("Expected one visible GPU at container index 0")
                handle = nvml.nvmlDeviceGetHandleByIndex(self.gpu_id)
            except Exception:
                nvml.nvmlShutdown()
                raise
        except Exception as exc:
            raise NvmlError(f"Failed to initialize NVML for GPU {self.gpu_id}: {exc}") from exc
        self._nvml = nvml
        self._handle = handle
        memory = _safe_call(nvml.nvmlDeviceGetMemoryInfo, handle)
        power_limit = _safe_call(nvml.nvmlDeviceGetPowerManagementLimit, handle)
        compute_capability = _safe_call(
            getattr(nvml, "nvmlDeviceGetCudaComputeCapability", lambda *_: None),
            handle,
        )
        return {
            "index": reported_index,
            "name": _decode(_safe_call(nvml.nvmlDeviceGetName, handle, default="unknown")),
            "compute_capability": (
                f"{compute_capability[0]}.{compute_capability[1]}"
                if compute_capability is not None
                else None
            ),
            "total_memory_mib": memory.total / (1024 * 1024) if memory is not None else None,
            "power_limit_w": (power_limit / 1000 if power_limit is not None else None),
            "persistence_mode": _safe_call(
                getattr(nvml, "nvmlDeviceGetPersistenceMode", lambda *_: None),
                handle,
            ),
            "driver_version": _decode(
                _safe_call(nvml.nvmlSystemGetDriverVersion, default="unknown")
            ),
        }

    def _process_count(self, function_name: str) -> int | None:
        """Count unique process IDs rather than NVML process records."""
        if self._nvml is None:
            return None
        function = getattr(self._nvml, function_name, None)
        if function is None:
            return None
        processes = _safe_call(function, self._handle)
        return len({int(process.pid) for process in processes}) if processes is not None else None

    def _sample(self) -> NvmlSample:
        if self._nvml is None or self._handle is None:
            raise NvmlError("NVML sampler is not initialized")
        nvml = self._nvml
        utilization = _safe_call(nvml.nvmlDeviceGetUtilizationRates, self._handle)
        memory = _safe_call(nvml.nvmlDeviceGetMemoryInfo, self._handle)
        throttle_mask = _safe_call(
            getattr(nvml, "nvmlDeviceGetCurrentClocksThrottleReasons", lambda *_: None),
            self._handle,
        )
        power_usage = _safe_call(nvml.nvmlDeviceGetPowerUsage, self._handle)
        power_limit = _safe_call(nvml.nvmlDeviceGetPowerManagementLimit, self._handle)
        return NvmlSample(
            relative_sec=max(0.0, time.perf_counter() - self._start_time),
            power_w=power_usage / 1000 if power_usage is not None else None,
            memory_used_mib=memory.used / (1024 * 1024) if memory is not None else None,
            gpu_utilization_percent=(utilization.gpu if utilization is not None else None),
            memory_utilization_percent=(utilization.memory if utilization is not None else None),
            temperature_c=_safe_call(
                nvml.nvmlDeviceGetTemperature,
                self._handle,
                getattr(nvml, "NVML_TEMPERATURE_GPU", 0),
            ),
            graphics_clock_mhz=_safe_call(
                nvml.nvmlDeviceGetClockInfo,
                self._handle,
                getattr(nvml, "NVML_CLOCK_GRAPHICS", 0),
            ),
            memory_clock_mhz=_safe_call(
                nvml.nvmlDeviceGetClockInfo,
                self._handle,
                getattr(nvml, "NVML_CLOCK_MEM", 2),
            ),
            power_limit_w=power_limit / 1000 if power_limit is not None else None,
            compute_process_count=self._process_count("nvmlDeviceGetComputeRunningProcesses"),
            graphics_process_count=self._process_count("nvmlDeviceGetGraphicsRunningProcesses"),
            throttle_reasons=decode_throttle_reasons(nvml, throttle_mask),
        )

    def sample_now(self) -> NvmlSample:
        """Collect and retain one sample."""
        sample = self._sample()
        with self._samples_lock:
            self._samples.append(sample)
        return sample

    def _sample_loop(self) -> None:
        while not self._stop_event.wait(self.interval_sec):
            try:
                self.sample_now()
            except NvmlError:
                return

    def start(self, start_time: float) -> None:
        """Start sampling relative to an externally owned monotonic timer."""
        if self._nvml is None:
            raise NvmlError("NVML sampler must be initialized before start")
        self._start_time = start_time
        self._samples = []
        self._stop_event.clear()
        self.sample_now()
        self._thread = threading.Thread(target=self._sample_loop, name="nvml-sampler", daemon=True)
        self._thread.start()

    def _stop_worker(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_sec * 2))
            if self._thread.is_alive():
                raise NvmlError("NVML worker did not stop; a driver call is still in progress")
            self._thread = None

    def stop(self) -> list[NvmlSample]:
        """Stop the background sampler and include one final sample."""
        self._stop_worker()
        self.sample_now()
        with self._samples_lock:
            return list(self._samples)

    def samples_relative_to(self, samples: list[NvmlSample], start_time: float) -> list[NvmlSample]:
        """Rebase sampler-relative timestamps to the measured process timer."""
        offset = start_time - self._start_time
        return [replace(sample, relative_sec=sample.relative_sec - offset) for sample in samples]

    def shutdown(self) -> None:
        """Release NVML state."""
        self._stop_worker()
        if self._nvml is not None:
            _safe_call(self._nvml.nvmlShutdown)
        self._nvml = None
        self._handle = None
