"""Producer-side lifecycle markers for a measured video process."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from trtvideo.artifacts import write_atomic_text

_SCHEMA_VERSION = 2
MARKER_CLOCK = "time.perf_counter_ns"
_RESERVED_CHECKPOINTS = {
    "process_started",
    "first_frame_completed",
    "last_frame_completed",
    "process_finished",
}


class LifecycleTimingError(RuntimeError):
    """Raised when lifecycle markers cannot produce valid timing scopes."""


@dataclass(frozen=True)
class FrameLifecycleMarkers:
    """Monotonic timestamps emitted by a measured frame producer."""

    first_frame_completed_ns: int
    last_frame_completed_ns: int
    processed_frames: int
    instrumentation: str
    phase_completed_ns: dict[str, int] = field(default_factory=dict)

    sdr_conversion: dict[str, str | None] | None = None

    def validate(self) -> None:
        if self.first_frame_completed_ns <= 0:
            raise LifecycleTimingError("First-frame timestamp must be positive")
        if self.last_frame_completed_ns < self.first_frame_completed_ns:
            raise LifecycleTimingError("Last-frame timestamp precedes first frame")
        if self.processed_frames <= 0:
            raise LifecycleTimingError("Processed frame count must be positive")
        if not self.instrumentation:
            raise LifecycleTimingError("Lifecycle instrumentation must be identified")
        for name, completed_ns in self.phase_completed_ns.items():
            if not name or name in _RESERVED_CHECKPOINTS:
                raise LifecycleTimingError(f"Invalid lifecycle phase name: {name!r}")
            if (
                not isinstance(completed_ns, int)
                or isinstance(completed_ns, bool)
                or completed_ns <= 0
            ):
                raise LifecycleTimingError(
                    f"Lifecycle phase {name!r} must have a positive integer timestamp"
                )


class LifecycleRecorder:
    """Collect optional production lifecycle markers without profiling stages."""

    def __init__(
        self,
        output_path: Path | None,
        *,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        self._output_path = output_path
        self._clock_ns = clock_ns
        self._first_frame_completed_ns: int | None = None
        self._last_frame_completed_ns: int | None = None
        self._phase_completed_ns: dict[str, int] = {}
        self.sdr_conversion: dict[str, str | None] | None = None

    @property
    def enabled(self) -> bool:
        return self._output_path is not None

    def mark_phase(self, name: str) -> None:
        if self.enabled:
            self._phase_completed_ns[name] = self._clock_ns()

    def mark_frame_completed(self) -> None:
        if not self.enabled:
            return
        completed_ns = self._clock_ns()
        if self._first_frame_completed_ns is None:
            self._first_frame_completed_ns = completed_ns
        self._last_frame_completed_ns = completed_ns

    def write(self, processed_frames: int) -> None:
        if (
            self._output_path is None
            or self._first_frame_completed_ns is None
            or self._last_frame_completed_ns is None
            or processed_frames <= 0
        ):
            return
        write_frame_markers(
            self._output_path,
            FrameLifecycleMarkers(
                first_frame_completed_ns=self._first_frame_completed_ns,
                last_frame_completed_ns=self._last_frame_completed_ns,
                processed_frames=processed_frames,
                instrumentation="trtvideo-frame-loop",
                phase_completed_ns=dict(self._phase_completed_ns),
                sdr_conversion=self.sdr_conversion,
            ),
        )


def write_frame_markers(path: Path, markers: FrameLifecycleMarkers) -> None:
    """Write child-process frame boundaries for the parent benchmark runner."""
    markers.validate()
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "clock": MARKER_CLOCK,
        **asdict(markers),
    }
    write_atomic_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
