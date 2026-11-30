"""CUDA event-based profiling and reports for pipeline stages."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, TextIO, TypedDict

from trtvideo.video.metadata import VideoMetadata

if TYPE_CHECKING:
    from trtvideo.runtime.cuda import CudaEvent


class ProfileSummary(TypedDict):
    warmup_frames: int
    frames: int
    processing_fps: float
    avg_frame_sec: float
    avg_frame_ms: float
    min_frame_ms: float
    max_frame_ms: float
    stage_ms: dict[str, float]


class ProfileCollector:
    """Aggregate stage timings using one set of events for the whole frame loop."""

    def __init__(
        self,
        stage_names: list[str],
        gpu_stages: list[str],
        synchronize: Callable[[], None],
        skip_warmup: int = 1,
    ) -> None:
        self.stage_names = stage_names
        self.gpu_stages = gpu_stages
        self._synchronize = synchronize
        self.skip_warmup = skip_warmup
        self.events: tuple[CudaEvent, ...] = ()
        self._frames = 0
        self._gpu_ms = dict.fromkeys(gpu_stages, 0.0)
        self._wall_times: dict[str, list[float]] = {
            name: [] for name in stage_names if name not in gpu_stages
        }
        self._summary_cache: ProfileSummary | None = None

    @contextmanager
    def capture(self, create_event: Callable[[], CudaEvent]) -> Generator[None, None, None]:
        """Own the stage boundaries only while the frame loop is running."""
        cleanup = ExitStack()
        events = []
        try:
            for _ in range(len(self.gpu_stages) + 1):
                event = create_event()
                cleanup.callback(event.close)
                events.append(event)
            self.events = tuple(events)
            yield
        except BaseException as error:
            try:
                cleanup.close()
            except Exception as close_error:
                error.add_note(f"Closing CUDA timing events also failed: {close_error}")
            raise
        else:
            cleanup.close()
        finally:
            self.events = ()

    def record_wall_time(self, stage_name: str, duration_s: float) -> None:
        """Record a wall-clock measurement for a CPU-bound stage (in seconds)."""
        self._wall_times[stage_name].append(duration_s)
        self._summary_cache = None

    def commit(self) -> None:
        """Read this frame's GPU intervals before recording over the events."""
        self._synchronize()
        intervals = [start.elapsed_time(end) for start, end in pairwise(self.events)]
        # Keep the warmup samples until we actually have a post-warmup frame.
        if self._frames == self.skip_warmup:
            self._gpu_ms = dict.fromkeys(self.gpu_stages, 0.0)
        for name, duration in zip(self.gpu_stages, intervals, strict=True):
            self._gpu_ms[name] += duration
        self._frames += 1
        self._summary_cache = None

    @property
    def committed_count(self) -> int:
        return self._frames

    def summary(self, frame_times: list[float]) -> ProfileSummary:
        """Return machine-readable profiling summary."""
        if self._summary_cache is not None:
            return self._summary_cache

        skip = self.skip_warmup if self._frames > self.skip_warmup else 0
        n = self._frames - skip

        stage_ms: dict[str, float] = {}
        if n > 0:
            for name in self.stage_names:
                if name in self._gpu_ms:
                    stage_ms[name] = self._gpu_ms[name] / n
                else:
                    wall_vals = self._wall_times.get(name, [])
                    if len(wall_vals) > skip:
                        vals = wall_vals[skip:]
                        stage_ms[name] = sum(vals) / len(vals) * 1000

        measured_frame_times = frame_times[skip:]
        wall_avg_sec = (
            sum(measured_frame_times) / len(measured_frame_times) if measured_frame_times else 0.0
        )
        min_frame_sec = min(measured_frame_times) if measured_frame_times else 0.0
        max_frame_sec = max(measured_frame_times) if measured_frame_times else 0.0
        processing_fps = 1.0 / wall_avg_sec if wall_avg_sec > 0 else 0.0
        result: ProfileSummary = {
            "warmup_frames": skip,
            "frames": len(measured_frame_times),
            "processing_fps": processing_fps,
            "avg_frame_sec": wall_avg_sec,
            "avg_frame_ms": wall_avg_sec * 1000,
            "min_frame_ms": min_frame_sec * 1000,
            "max_frame_ms": max_frame_sec * 1000,
            "stage_ms": stage_ms,
        }
        self._summary_cache = result
        return result

    def print_table(
        self,
        in_w: int,
        in_h: int,
        out_w: int,
        out_h: int,
        frame_times: list[float],
        output: TextIO | None = None,
    ) -> None:
        """Print the profiling table."""
        summary = self.summary(frame_times)
        n = int(summary["frames"])
        if n == 0:
            return

        stage_ms = summary["stage_ms"]
        rows = [
            (name if name in self.gpu_stages else name + " *", stage_ms[name])
            for name in self.stage_names
            if name in stage_ms
        ]

        total_avg = sum(ms for _, ms in rows)
        stream = output if output is not None else sys.stderr

        sep = "=" * 65
        dash = "-" * 65
        print(f"\n{sep}", file=stream)
        print(
            f"Profiling: {n} frames, {in_w}x{in_h} \u2192 {out_w}x{out_h}",
            file=stream,
        )
        print(sep, file=stream)
        print(f"{'Stage':<40s} {'Average':>8s} {'Share':>8s}", file=stream)
        print(dash, file=stream)
        for label, ms in rows:
            pct = ms / total_avg * 100 if total_avg > 0 else 0
            print(f"{label:<40s} {ms:>7.1f}ms {pct:>7.1f}%", file=stream)
        print(dash, file=stream)
        print(f"{'TOTAL':<40s} {total_avg:>7.1f}ms {'100.0%':>8s}", file=stream)

        print(f"{'FPS (processing)':<40s} {summary['processing_fps']:>7.1f}", file=stream)
        print(sep, file=stream)


def write_profile_report(
    output_path: Path,
    *,
    collector: ProfileCollector,
    gpu_name: str,
    output_size: tuple[int, int],
    video_info: VideoMetadata,
    engine_path: Path,
    input_path: Path,
    media_output_path: Path,
    frame_times: list[float],
    wall_total_sec: float,
    stage_key_map: dict[str, str],
) -> None:
    """Write the machine-readable report for an isolated stage profile."""
    profile = collector.summary(frame_times)
    stage_ms = profile.get("stage_ms", {})
    normalized_stage_ms = {stage_key_map.get(name, name): value for name, value in stage_ms.items()}
    report = {
        "engine": str(engine_path),
        "gpu": gpu_name,
        "input": str(input_path),
        "output": str(media_output_path),
        "input_resolution": f"{video_info.width}x{video_info.height}",
        "output_resolution": f"{output_size[0]}x{output_size[1]}",
        "processed_frames": len(frame_times),
        "frames": profile.get("frames", len(frame_times)),
        "warmup_frames": profile.get("warmup_frames", 0),
        "processing_fps": profile.get("processing_fps", 0.0),
        "throughput_fps": (len(frame_times) / wall_total_sec if wall_total_sec > 0 else 0.0),
        "avg_frame_sec": profile.get("avg_frame_sec", 0.0),
        "avg_frame_ms": profile.get("avg_frame_ms", 0.0),
        "min_frame_ms": profile.get("min_frame_ms", 0.0),
        "max_frame_ms": profile.get("max_frame_ms", 0.0),
        "wall_total_sec": wall_total_sec,
        "stage_ms": normalized_stage_ms,
        "gpu_peak_mem_mb": None,  # CV-CUDA exposes no allocator peak.
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
