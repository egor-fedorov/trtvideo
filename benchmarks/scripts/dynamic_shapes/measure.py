"""Process-wall timings and PID-attributed memory, separate from quality captures."""

import resource
import time
from pathlib import Path

from benchmarks.scripts.dynamic_shapes.contract import write
from benchmarks.scripts.dynamic_shapes.quality import check_output, video, video_command
from benchmarks.scripts.runtime.nvml import NvmlSampler, summarize_samples, write_samples
from benchmarks.scripts.runtime.process import run_logged
from trtvideo.benchmarking.lifecycle import load_frame_markers, summarize_lifecycle


class ProcessSampler(NvmlSampler):
    def __init__(self):
        super().__init__(0)
        self.pid_samples = []

    def _sample(self):
        sample = super()._sample()
        assert self._nvml is not None
        try:
            values = {
                p.pid: p.usedGpuMemory
                for p in self._nvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
            }
        except self._nvml.NVMLError:
            values = None
        self.pid_samples.append((sample.relative_sec, values))
        return sample


def cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def measure(
    plans: Path, output: Path, size: str, mode: str, round_no: int, environment: dict
) -> dict:
    directory = output / size / f"round-{round_no:02d}" / mode
    video(plans, size, mode, directory / "warmup", 100)
    time.sleep(10)
    command = video_command(plans, size, mode, directory, 1000)
    sampler = ProcessSampler()
    try:
        if sampler.initialize() != environment:
            raise ValueError("GPU/driver/power environment changed")
        sampler.start(time.perf_counter())
        before = cpu_seconds()
        result = run_logged(
            [command], directory / "stdout.log", directory / "stderr.log", label="timed worker"
        )
        cpu_time = cpu_seconds() - before
        samples = sampler.samples_relative_to(sampler.stop(), result.process_started_ns / 1e9)
    finally:
        sampler.shutdown()
    write_samples(directory / "nvml.jsonl", samples)
    if result.returncode:
        raise RuntimeError(f"Worker exited {result.returncode}; see {directory}/stderr.log")
    timing = summarize_lifecycle(
        process_started_ns=result.process_started_ns,
        process_finished_ns=result.process_finished_ns,
        expected_frames=1000,
        markers=load_frame_markers(directory / "output.lifecycle.json"),
    )
    wall = timing["total_sec"]
    stats = summarize_samples(samples, wall_time_sec=wall, frames=1000)
    pid = int((directory / "output.pid").read_text())
    acquired = []
    unavailable = False
    for timestamp, processes in sampler.pid_samples:
        if processes is None:
            unavailable = True
        elif pid in processes:
            value = processes[pid]
            if value is None or not 0 < value <= environment["total_memory_mib"] * 2**20:
                unavailable = True
            else:
                acquired.append([timestamp, value / 2**20])
    write(directory / "pid-memory.json", acquired)
    peak = max((s[1] for s in acquired), default=None)
    errors = [
        e
        for e in stats["errors"]
        if e != "A graphics process was active on the benchmark GPU"
        and not e.startswith("Graphics process count exceeded declared limit: ")
    ]
    if unavailable or peak is None:
        errors.append("Per-process GPU memory unavailable")
    check_output(directory, size, 1000)
    row = {
        "size": size,
        "mode": mode,
        "round": round_no,
        "fps": 1000 / wall,
        "startup_sec": timing["startup_sec"],
        "cpu_cores": cpu_time / wall,
        "peak_pid_mib": peak,
        "valid": not errors,
        "errors": errors,
        "canonical_nvml": stats,
        "lifecycle": timing,
    }
    write(directory / "row.json", row)
    return row
