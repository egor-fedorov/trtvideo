from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.scripts.runtime.lifecycle import (
    load_frame_markers,
    median_detailed_phase_intervals,
    summarize_lifecycle,
)
from tests.unit.benchmarks.video_evidence import SDR_CONVERSION
from trtvideo.benchmarking.lifecycle import (
    FrameLifecycleMarkers,
    LifecycleRecorder,
    LifecycleTimingError,
    write_frame_markers,
)


def markers() -> FrameLifecycleMarkers:
    return FrameLifecycleMarkers(
        first_frame_completed_ns=2_000_000_000,
        last_frame_completed_ns=11_000_000_000,
        processed_frames=10,
        instrumentation="test-frame-loop",
    )


def test_lifecycle_scopes_exhaust_process_wall_time() -> None:
    summary = summarize_lifecycle(
        process_started_ns=1_000_000_000,
        process_finished_ns=13_000_000_000,
        markers=markers(),
        expected_frames=10,
    )

    assert summary["startup_sec"] == 1.0
    assert summary["steady_state_frame_loop_sec"] == 9.0
    assert summary["finalize_mux_sec"] == 2.0
    assert summary["total_sec"] == 12.0
    assert summary["steady_state_frames"] == 9


def test_lifecycle_markers_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "lifecycle.json"

    write_frame_markers(path, markers())

    assert load_frame_markers(path) == markers()


def test_harness_reads_schema_one_without_phase_checkpoints(tmp_path: Path) -> None:
    path = tmp_path / "v1.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "clock": "time.perf_counter_ns",
                "first_frame_completed_ns": 2000000000,
                "last_frame_completed_ns": 11000000000,
                "processed_frames": 10,
                "instrumentation": "test-frame-loop",
            }
        )
    )
    assert load_frame_markers(path) == markers()


def test_lifecycle_recorder_emits_production_markers(tmp_path: Path) -> None:
    ticks = iter([1_100_000_000, 2_000_000_000, 3_000_000_000])
    path = tmp_path / "lifecycle.json"
    recorder = LifecycleRecorder(path, clock_ns=lambda: next(ticks))
    recorder.sdr_conversion = SDR_CONVERSION

    recorder.mark_phase("pipeline_created")
    recorder.mark_frame_completed()
    recorder.mark_frame_completed()
    recorder.write(2)

    payload = json.loads(path.read_text())
    assert payload["schema_version"] == 2
    assert payload["clock"] == "time.perf_counter_ns"
    assert load_frame_markers(path) == FrameLifecycleMarkers(
        first_frame_completed_ns=2_000_000_000,
        last_frame_completed_ns=3_000_000_000,
        processed_frames=2,
        instrumentation="trtvideo-frame-loop",
        phase_completed_ns={"pipeline_created": 1_100_000_000},
        sdr_conversion=SDR_CONVERSION,
    )


def test_disabled_lifecycle_recorder_is_a_noop() -> None:
    recorder = LifecycleRecorder(None, clock_ns=lambda: pytest.fail("clock was read"))

    recorder.mark_phase("pipeline_created")
    recorder.mark_frame_completed()
    recorder.write(1)


def test_lifecycle_reports_detailed_phase_intervals() -> None:
    detailed_markers = FrameLifecycleMarkers(
        first_frame_completed_ns=2_000_000_000,
        last_frame_completed_ns=11_000_000_000,
        processed_frames=10,
        instrumentation="test-frame-loop",
        phase_completed_ns={
            "pipeline_created": 1_100_000_000,
            "encoder_initialized": 1_800_000_000,
            "frame_loop_completed": 11_100_000_000,
            "mux_completed": 12_000_000_000,
        },
    )

    summary = summarize_lifecycle(
        process_started_ns=1_000_000_000,
        process_finished_ns=13_000_000_000,
        markers=detailed_markers,
        expected_frames=10,
    )

    detailed = summary["detailed"]
    assert detailed["checkpoints_from_process_start_sec"]["pipeline_created"] == 0.1
    assert detailed["intervals_sec"]["pipeline_created_to_encoder_initialized"] == 0.7
    assert detailed["intervals_sec"]["last_frame_completed_to_frame_loop_completed"] == 0.1
    assert detailed["intervals_sec"]["mux_completed_to_process_finished"] == 1.0


def test_lifecycle_rejects_detailed_phase_outside_process() -> None:
    invalid_markers = FrameLifecycleMarkers(
        first_frame_completed_ns=2_000_000_000,
        last_frame_completed_ns=11_000_000_000,
        processed_frames=10,
        instrumentation="test-frame-loop",
        phase_completed_ns={"pipeline_created": 500_000_000},
    )

    with pytest.raises(LifecycleTimingError, match="outside the measured process"):
        summarize_lifecycle(
            process_started_ns=1_000_000_000,
            process_finished_ns=13_000_000_000,
            markers=invalid_markers,
            expected_frames=10,
        )


def test_one_frame_and_tied_phases_aggregate_with_the_untied_run():
    def summary(encoder, loop):
        return summarize_lifecycle(
            process_started_ns=1,
            process_finished_ns=7,
            markers=FrameLifecycleMarkers(
                first_frame_completed_ns=4,
                last_frame_completed_ns=4,
                processed_frames=1,
                instrumentation="test",
                phase_completed_ns={"frame_loop_completed": loop, "encoder_initialized": encoder},
            ),
            expected_frames=1,
        )

    tied = summary(4, 4)
    assert tied["steady_state_frames"] == 0
    intervals = median_detailed_phase_intervals([tied, summary(2, 6)])
    assert intervals["encoder_initialized_to_first_frame_completed"] == 1e-9
    assert intervals["first_frame_completed_to_last_frame_completed"] == 0
    assert intervals["last_frame_completed_to_frame_loop_completed"] == 1e-9


def test_lifecycle_aggregates_detailed_interval_medians() -> None:
    summaries = [
        {"detailed": {"intervals_sec": {"runtime_to_decoder": 0.2}}},
        {"detailed": {"intervals_sec": {"runtime_to_decoder": 0.4}}},
        {"detailed": {"intervals_sec": {"runtime_to_decoder": 0.3}}},
    ]

    assert median_detailed_phase_intervals(summaries) == {"runtime_to_decoder": 0.3}


def test_lifecycle_rejects_mixed_detailed_instrumentation() -> None:
    with pytest.raises(LifecycleTimingError, match="missing from some runs"):
        median_detailed_phase_intervals(
            [
                {"detailed": {"intervals_sec": {"runtime_to_decoder": 0.2}}},
                {},
            ]
        )


def test_lifecycle_rejects_marker_outside_process() -> None:
    with pytest.raises(LifecycleTimingError, match="precedes measured process"):
        summarize_lifecycle(
            process_started_ns=3_000_000_000,
            process_finished_ns=13_000_000_000,
            markers=markers(),
            expected_frames=10,
        )


def test_lifecycle_rejects_frame_count_mismatch() -> None:
    with pytest.raises(LifecycleTimingError, match="frame count mismatch"):
        summarize_lifecycle(
            process_started_ns=1_000_000_000,
            process_finished_ns=13_000_000_000,
            markers=markers(),
            expected_frames=11,
        )
