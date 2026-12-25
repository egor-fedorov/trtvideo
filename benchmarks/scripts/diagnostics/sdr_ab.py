"""Within-host SDR rollout check, separate from comparative benchmark evidence."""

from __future__ import annotations

import argparse
import importlib
import os
import resource
import select
import signal
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager, suppress
from importlib.metadata import PackageNotFoundError, version
from itertools import pairwise
from pathlib import Path
from statistics import median
from types import ModuleType
from typing import Any

from benchmarks.scripts.contracts.manifest import validate_sdr_conversion
from benchmarks.scripts.runtime.io import sha256_file, write_json
from benchmarks.scripts.runtime.lifecycle import load_frame_markers
from benchmarks.scripts.runtime.nvml import (
    INVALID_THROTTLE_REASONS,
    MAX_GAP_INTERVALS,
    decode_throttle_reasons,
)

ROOT = Path(__file__).resolve().parents[3]
VIDEO = ROOT / "videos/benchmarks/madrid_2021_05_06_720p24_h264.mp4"
MODULE = ROOT / "src/trtvideo/video/nvcodec/sdr_processor.py"
CONTROL, FUSED = "cvcuda", "fused-bt709-fp32"
INTERVAL_MS = 20
PAIRS = 4
THRESHOLDS = {
    "min_median_paired_fps_gain_pct": 1,
    "min_positive_pairs": 3,
    "max_median_cold_delta_ms": 100,
    "max_gap_ms": MAX_GAP_INTERVALS * INTERVAL_MS,
}
CHILD_SETUP = """
import sys
from pathlib import Path
from trtvideo.video.nvcodec import sdr_processor
print(Path(sdr_processor.__file__).resolve().relative_to(Path.cwd()), flush=True)
"""
CHILD = (
    CHILD_SETUP
    + f"""
sdr_processor.FUSED_SDR_DEFAULT = sys.argv.pop(1) == {FUSED!r}
from trtvideo.cli.main import main
raise SystemExit(main())
"""
)


def plan() -> list[tuple[str, int, int, tuple[str, str]]]:
    """Prime the shared cache once per backend, outside the two paired series."""
    return [
        (phase, frames, pair, (CONTROL, FUSED) if pair % 2 else (FUSED, CONTROL))
        for phase, frames, count in (("cold", 17, PAIRS), ("prime", 17, 1), ("long", 1000, PAIRS))
        for pair in range(1, count + 1)
    ]


def check_destination(dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(f"Expected a new --output-dir: {dest}")
    if dest.is_relative_to(ROOT):
        # A trailing slash lets Git match directory rules before the directory exists.
        relative = dest.relative_to(ROOT).as_posix() + "/"
        result = subprocess.run(["git", "check-ignore", "-q", "--", relative], cwd=ROOT)
        if result.returncode:
            raise ValueError(
                "Use a Git-ignored --output-dir (e.g. artefacts/sdr-ab) or one outside the checkout"
            )


def sources(engine: Path) -> dict[str, str]:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Run from a clean checkout and keep outputs outside Git")
    return {
        "revision": git("rev-parse", "HEAD"),
        "processor_sha256": sha256_file(MODULE),
        "kernel_sha256": sha256_file(MODULE.with_name("sdr_bt709.cu")),
        "engine_sha256": sha256_file(engine),
        "input_sha256": sha256_file(VIDEO),
    }


def sample(nv: ModuleType, gpu: Any, pid: int, start: int) -> dict[str, Any]:
    stamp = time.perf_counter_ns() - start
    compute = nv.nvmlDeviceGetComputeRunningProcesses(gpu)
    graphics = nv.nvmlDeviceGetGraphicsRunningProcesses(gpu)
    return {
        "relative_ns": stamp,
        "clock_mask": nv.nvmlDeviceGetCurrentClocksEventReasons(gpu),
        "foreign_process": any(p.pid != pid for p in [*compute, *graphics]),
        "process_bytes": next((p.usedGpuMemory for p in compute if p.pid == pid), None),
    }


def telemetry(nv: ModuleType, samples: list[dict[str, Any]], wall_ns: int) -> dict[str, Any]:
    times = [0, *(s["relative_ns"] for s in samples), wall_ns]
    gaps = [b - a for a, b in pairwise(times)]
    masks = sorted({s["clock_mask"] for s in samples})
    reasons = {name for mask in masks for name in decode_throttle_reasons(nv, mask) or ()}
    if any(s["foreign_process"] for s in samples):
        raise ValueError("Foreign GPU process observed")
    if invalid := reasons & INVALID_THROTTLE_REASONS:
        raise ValueError(f"GPU slowdown observed: {sorted(invalid)}")
    limit_ns = THRESHOLDS["max_gap_ms"] * 1_000_000
    if min(gaps) <= 0 or max(gaps) > limit_ns:
        raise ValueError("Missing or non-monotonic NVML coverage")

    # NVML may not list the child before CUDA initialization or after context teardown.
    # Inside that window a successful board poll is not evidence of process memory.
    indices = [i for i, s in enumerate(samples) if s["process_bytes"] is not None]
    memory = [samples[i]["process_bytes"] for i in indices]
    if len(memory) < 2 or any(type(v) is not int or v < 0 for v in memory) or not max(memory):
        raise ValueError("Missing or invalid process VRAM samples")
    memory_gap = max(
        samples[j]["relative_ns"] - samples[i]["relative_ns"] for i, j in pairwise(indices)
    )
    if indices[-1] - indices[0] + 1 != len(memory) or memory_gap > limit_ns:
        raise ValueError(f"Missing process VRAM coverage (max PID gap {memory_gap / 1e6:g} ms)")
    return {
        "sample_count": len(samples),
        "memory_samples": len(memory),
        "peak_process_mib": max(memory) / 2**20,
        "max_gap_ms": max(gaps) / 1e6,
        "max_memory_gap_ms": memory_gap / 1e6,
        "clock_masks": masks,
        "clock_reasons": sorted(reasons),
    }


def measure(nv: ModuleType, gpu: Any, argv: list[str], work: Path, cache: Path) -> dict[str, Any]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "CUDA_CACHE_PATH": str(cache)}
    samples = []
    with (work / "module.txt").open("wb") as out, (work / "stderr.log").open("wb") as err:
        # This runner waits for exactly one child between readings. Probe and
        # validation subprocesses run outside this interval.
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.perf_counter_ns()
        process = subprocess.Popen(
            argv, cwd=ROOT, env=env, stdout=out, stderr=err, start_new_session=True
        )
        try:
            # pidfd wakes immediately on exit, rather than quantizing wall time to a sample.
            with os.fdopen(os.pidfd_open(process.pid), "rb", buffering=0) as fd:
                poller = select.poll()
                poller.register(fd, select.POLLIN)
                while True:
                    samples.append(sample(nv, gpu, process.pid, start))
                    if poller.poll(INTERVAL_MS):
                        break
                    if time.perf_counter_ns() - start > 300_000_000_000:
                        raise TimeoutError(work)
            code = process.wait()
            wall = time.perf_counter_ns() - start
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
        finally:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    write_json(work / "nvml.json", {"wall_ns": wall, "samples": samples})
    if code:
        raise RuntimeError(f"Child exited with {code}; see {work / 'stderr.log'}")
    loaded = (work / "module.txt").read_text().strip()
    if loaded != MODULE.relative_to(ROOT).as_posix():
        raise ValueError(f"Unexpected SDR module: {loaded}")
    cpu_sec = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    return {
        "wall_ns": wall,
        "cpu_sec": cpu_sec,
        "cpu_cores": cpu_sec * 1e9 / wall,
        "module_path": loaded,
        "processor_sha256": sha256_file(MODULE),
        **telemetry(nv, samples, wall),
    }


def trial(
    nv: ModuleType,
    gpu: Any,
    engine: Path,
    work: Path,
    cache: Path,
    backend: str,
    frames: int,
    *,
    child_args: list[str] | None = None,
) -> dict[str, Any]:
    work.mkdir()
    cache.mkdir(exist_ok=True)
    output = work / "output.mp4"
    markers = work / "lifecycle.json"
    argv = [
        sys.executable,
        "-B",
        "-c",
        *(child_args or [CHILD, backend]),
        "--engine",
        str(engine),
        "--input",
        str(VIDEO),
        "--output",
        str(output),
        "--bitrate-mbps",
        "12",
        "--max-frames",
        str(frames),
        "--benchmark-lifecycle-json",
        str(markers),
        "--quiet",
    ]
    row = measure(nv, gpu, argv, work, cache)
    lifecycle = load_frame_markers(markers)
    conversion = validate_sdr_conversion(lifecycle.sdr_conversion)
    if conversion["backend"] != backend:
        raise ValueError(f"Unexpected conversion for {backend}: {conversion}")
    packets = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            str(output),
        ]
    )
    if lifecycle.processed_frames != frames or int(packets) != frames:
        raise ValueError(f"Incorrect number of frames: {work}")
    return {
        **row,
        "run": work.name,
        "frames": frames,
        "fps": frames * 1e9 / row["wall_ns"],
        "conversion": conversion,
        "output_sha256": sha256_file(output),
    }


def decision(
    cold: list[float], gains: list[float], peaks: dict[str, list[float]]
) -> dict[str, Any]:
    if any(len(series) != PAIRS for series in (cold, gains, peaks[CONTROL], peaks[FUSED])):
        raise ValueError("Incomplete SDR pairs")
    memory = {arm: median(values) for arm, values in peaks.items()}
    positive = sum(gain > 0 for gain in gains)
    cold_delta = median(cold)
    fps_gain = median(gains)
    return {
        "paired_cold_delta_ms": cold,
        "median_cold_delta_ms": cold_delta,
        "paired_fps_gain_pct": gains,
        "median_paired_fps_gain_pct": fps_gain,
        "positive_pairs": positive,
        "median_peak_process_mib": memory,
        "passed": (
            cold_delta <= THRESHOLDS["max_median_cold_delta_ms"]
            and fps_gain >= THRESHOLDS["min_median_paired_fps_gain_pct"]
            and positive >= THRESHOLDS["min_positive_pairs"]
            and memory[FUSED] < memory[CONTROL]
        ),
    }


@contextmanager
def dedicated_gpu(nv: ModuleType, dest: Path) -> Generator[tuple[Any, dict[str, Any]], None, None]:
    check_destination(dest)
    packages = {}
    for name in (
        "tensorrt-cu13",
        "cuda-bindings",
        "cvcuda-cu13",
        "nvidia-cuda-nvrtc",
        "PyNvVideoCodec",
        "nvidia-ml-py",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError as exc:
            raise ValueError(
                f"Missing {name} package metadata. Use the native GPU environment: "
                "uv run --locked --no-dev --extra gpu --group benchmark"
            ) from exc
    nv.nvmlInit()
    try:
        if nv.nvmlDeviceGetCount() != 1:
            raise ValueError("Expected a single dedicated GPU")
        gpu = nv.nvmlDeviceGetHandleByIndex(0)
        if nv.nvmlDeviceGetComputeRunningProcesses(gpu) or nv.nvmlDeviceGetGraphicsRunningProcesses(
            gpu
        ):
            raise ValueError("GPU is not dedicated")
        yield (
            gpu,
            {
                "interval_ms": INTERVAL_MS,
                "require_identical_mp4_per_length": True,
                "require_continuous_process_memory": True,
                "gpu": nv.nvmlDeviceGetName(gpu),
                "power_limit_mw": nv.nvmlDeviceGetPowerManagementLimit(gpu),
                "driver": nv.nvmlSystemGetDriverVersion(),
                "python": sys.version,
                "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[
                    0
                ],
                "packages": packages,
            },
        )
    finally:
        nv.nvmlShutdown()


def run(nv: ModuleType, engine: Path, dest: Path) -> bool:
    dest = dest.resolve()
    with dedicated_gpu(nv, dest) as (gpu, environment):
        return run_series(nv, gpu, engine, dest, environment)


def run_series(
    nv: ModuleType, gpu: Any, engine: Path, dest: Path, environment: dict[str, Any]
) -> bool:
    identity = sources(engine)
    protocol = {
        **identity,
        **environment,
        "plan": plan(),
        "thresholds": THRESHOLDS,
        "require_lower_median_peak_process_vram": True,
    }
    dest.mkdir(parents=True)
    write_json(dest / "protocol.json", protocol)
    hashes: dict[int, str] = {}
    cold, gains = [], []
    peaks: dict[str, list[float]] = {CONTROL: [], FUSED: []}
    for phase, frames, pair, order in plan():
        rows = {}
        for arm in order:
            work = dest / f"{phase}-{pair}-{arm}"
            print(work.name, flush=True)
            cache = work / "cache" if phase == "cold" else dest / "warm-cache"
            row = trial(nv, gpu, engine, work, cache, arm, frames)
            row["revision"] = identity["revision"]
            write_json(work / "row.json", row)
            if row["processor_sha256"] != identity["processor_sha256"]:
                raise ValueError(f"SDR module changed: {work}")
            if nv.nvmlDeviceGetPowerManagementLimit(gpu) != protocol["power_limit_mw"]:
                raise ValueError(f"Power limit changed: {work}")
            if hashes.setdefault(frames, row["output_sha256"]) != row["output_sha256"]:
                raise ValueError(f"Output mismatch: {work}")
            rows[arm] = row
        fused_ns = rows[FUSED]["wall_ns"]
        delta_ns = fused_ns - rows[CONTROL]["wall_ns"]
        if phase == "cold":
            cold.append(delta_ns / 1e6)
        elif phase == "long":
            # Equal frame counts cancel. Use the raw times, not displayed FPS.
            gains.append(-100 * delta_ns / fused_ns)
            for arm in order:
                peaks[arm].append(rows[arm]["peak_process_mib"])
    if sources(engine) != identity:
        raise ValueError("Source revision, input or engine changed")
    result = decision(cold, gains, peaks)
    write_json(dest / "decision.json", result)
    print(result)
    return result["passed"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        nv = importlib.import_module("pynvml")
    except ModuleNotFoundError:
        parser.error("Use a native GPU environment with the benchmark dependency group")
    try:
        return 0 if run(nv, args.engine.resolve(), args.output_dir) else 1
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    except nv.NVMLError as exc:
        parser.error(f"NVML: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
