"""Read frame markers and summarize the measured process for benchmark evidence."""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from trtvideo.benchmarking.lifecycle import (
    MARKER_CLOCK,
    FrameLifecycleMarkers,
    LifecycleTimingError,
)

_SUPPORTED_SCHEMA_VERSIONS = {1, 2}
_BOUNDARY_CONTRACT = (
    "process_start -> first_frame_completed -> last_frame_completed -> process_exit"
)
# Marker JSON objects have no ordering contract. Only use pipeline order to
# break ties; distinct timestamps are always authoritative.
_CHECKPOINT_ORDER = (
    "process_started",
    "pipeline_created",
    "video_probed",
    "preservation_preflight_completed",
    "runtime_initialized",
    "decoder_initialized",
    "encoder_initialized",
    "first_frame_completed",
    "last_frame_completed",
    "frame_loop_completed",
    "encoder_drained",
    "mux_input_closed",
    "mux_completed",
    "pipeline_finalized",
    "cleanup_completed",
    "output_committed",
    "reporting_started",
    "process_finished",
)


def load_frame_markers(path: Path) -> FrameLifecycleMarkers:
    """Load and validate frame boundaries emitted by a measured subprocess."""
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LifecycleTimingError(f"Cannot read lifecycle markers {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise LifecycleTimingError("Lifecycle marker document must be a JSON object")
    if payload.get("schema_version") not in _SUPPORTED_SCHEMA_VERSIONS:
        raise LifecycleTimingError("Unsupported lifecycle marker schema")
    if payload.get("clock") != MARKER_CLOCK:
        raise LifecycleTimingError("Lifecycle marker clock does not match runner clock")
    try:
        phase_payload = payload.get("phase_completed_ns", {})
        if not isinstance(phase_payload, dict):
            raise TypeError("phase_completed_ns must be an object")
        markers = FrameLifecycleMarkers(
            first_frame_completed_ns=int(payload["first_frame_completed_ns"]),
            last_frame_completed_ns=int(payload["last_frame_completed_ns"]),
            processed_frames=int(payload["processed_frames"]),
            instrumentation=str(payload["instrumentation"]),
            sdr_conversion=payload.get("sdr_conversion"),
            phase_completed_ns={
                str(name): int(completed_ns) for name, completed_ns in phase_payload.items()
            },
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise LifecycleTimingError("Lifecycle marker document is incomplete") from exc
    markers.validate()
    return markers


def _detailed_phase_summary(
    *,
    process_started_ns: int,
    process_finished_ns: int,
    markers: FrameLifecycleMarkers,
) -> dict[str, Any] | None:
    if not markers.phase_completed_ns:
        return None

    checkpoints = {
        "process_started": process_started_ns,
        **markers.phase_completed_ns,
        "first_frame_completed": markers.first_frame_completed_ns,
        "last_frame_completed": markers.last_frame_completed_ns,
        "process_finished": process_finished_ns,
    }
    for name, completed_ns in checkpoints.items():
        if completed_ns < process_started_ns or completed_ns > process_finished_ns:
            raise LifecycleTimingError(
                f"Lifecycle checkpoint {name!r} falls outside the measured process"
            )

    priority = {name: index for index, name in enumerate(_CHECKPOINT_ORDER)}
    ordered = sorted(checkpoints.items(), key=lambda item: (item[1], priority.get(item[0], 1)))
    intervals_sec = {
        f"{previous_name}_to_{name}": (completed_ns - previous_ns) / 1_000_000_000
        for (previous_name, previous_ns), (name, completed_ns) in zip(
            ordered[:-1],
            ordered[1:],
            strict=True,
        )
    }
    return {
        "checkpoints_from_process_start_sec": {
            name: (completed_ns - process_started_ns) / 1_000_000_000
            for name, completed_ns in ordered
        },
        "intervals_sec": intervals_sec,
    }


def median_detailed_phase_intervals(
    lifecycle_summaries: Iterable[dict[str, Any]],
) -> dict[str, float]:
    """Aggregate project-specific lifecycle intervals across measured runs."""
    summaries = list(lifecycle_summaries)
    detailed_reports = [summary.get("detailed") for summary in summaries]
    if not any(detailed_reports):
        return {}
    if not all(isinstance(report, dict) for report in detailed_reports):
        raise LifecycleTimingError("Detailed lifecycle phases are missing from some runs")
    reports = [report for report in detailed_reports if isinstance(report, dict)]

    raw_interval_reports = [report.get("intervals_sec") for report in reports]
    if not all(isinstance(intervals, dict) for intervals in raw_interval_reports):
        raise LifecycleTimingError("Detailed lifecycle interval data is incomplete")
    interval_reports = [
        intervals for intervals in raw_interval_reports if isinstance(intervals, dict)
    ]

    expected_names = set(interval_reports[0])
    if any(set(intervals) != expected_names for intervals in interval_reports[1:]):
        raise LifecycleTimingError("Detailed lifecycle phase names changed between runs")

    medians: dict[str, float] = {}
    for name in sorted(expected_names):
        values = [intervals[name] for intervals in interval_reports]
        if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in values):
            raise LifecycleTimingError(f"Detailed lifecycle interval {name!r} is invalid")
        medians[name] = float(statistics.median(values))
    return medians


def summarize_lifecycle(
    *,
    process_started_ns: int,
    process_finished_ns: int,
    markers: FrameLifecycleMarkers,
    expected_frames: int,
) -> dict[str, Any]:
    """Split measured process wall time into three exhaustive lifecycle scopes."""
    markers.validate()
    if expected_frames <= 0:
        raise LifecycleTimingError("Expected frame count must be positive")
    if markers.processed_frames != expected_frames:
        raise LifecycleTimingError(
            "Lifecycle frame count mismatch: "
            f"expected {expected_frames}, got {markers.processed_frames}"
        )
    if process_finished_ns <= process_started_ns:
        raise LifecycleTimingError("Measured process duration must be positive")
    if markers.first_frame_completed_ns < process_started_ns:
        raise LifecycleTimingError("First-frame marker precedes measured process")
    if markers.last_frame_completed_ns > process_finished_ns:
        raise LifecycleTimingError("Last-frame marker follows measured process")

    startup_ns = markers.first_frame_completed_ns - process_started_ns
    steady_ns = markers.last_frame_completed_ns - markers.first_frame_completed_ns
    finalize_ns = process_finished_ns - markers.last_frame_completed_ns
    total_ns = process_finished_ns - process_started_ns
    summary = {
        "clock": MARKER_CLOCK,
        "boundary_contract": _BOUNDARY_CONTRACT,
        "instrumentation": markers.instrumentation,
        "startup_sec": startup_ns / 1_000_000_000,
        "steady_state_frame_loop_sec": steady_ns / 1_000_000_000,
        "finalize_mux_sec": finalize_ns / 1_000_000_000,
        "total_sec": total_ns / 1_000_000_000,
        "processed_frames": markers.processed_frames,
        "steady_state_frames": max(0, markers.processed_frames - 1),
    }
    if markers.sdr_conversion is not None:
        summary["sdr_conversion"] = markers.sdr_conversion
    detailed = _detailed_phase_summary(
        process_started_ns=process_started_ns,
        process_finished_ns=process_finished_ns,
        markers=markers,
    )
    if detailed is not None:
        summary["detailed"] = detailed
    return summary
