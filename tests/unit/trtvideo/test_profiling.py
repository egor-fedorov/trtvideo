from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from trtvideo.diagnostics.profiling import ProfileCollector, write_profile_report
from trtvideo.diagnostics.timing import FrameTimings
from trtvideo.video.metadata import VideoMetadata


class FakeEvent:
    def __init__(self, timestamp_ms: float = 0.0):
        self.timestamp_ms = timestamp_ms
        self.closed = False

    def elapsed_time(self, end_event: FakeEvent) -> float:
        assert not self.closed and not end_event.closed
        return end_event.timestamp_ms - self.timestamp_ms

    def close(self) -> None:
        assert not self.closed
        self.closed = True


def test_many_profiled_frames_reuse_five_events_and_average_after_warmup() -> None:
    synchronizations = 0
    allocated = []

    def synchronize() -> None:
        nonlocal synchronizations
        synchronizations += 1

    def create_event() -> FakeEvent:
        event = FakeEvent()
        allocated.append(event)
        return event

    gpu_stages = ["pre", "infer", "post", "encode"]
    collector = ProfileCollector(
        [*gpu_stages, "cpu"],
        gpu_stages=gpu_stages,
        synchronize=synchronize,
        skip_warmup=1,
    )
    frame_times = FrameTimings(1)
    with collector.capture(create_event):
        for i in range(1, 1001):
            for event, stamp in zip(allocated, [0, i, i + 2, i + 5, i + 9], strict=True):
                event.timestamp_ms = stamp
            frame_times.record(0.010 if i == 1 else 0.020)
            collector.record_wall_time("cpu", (2 if i == 1 else 1) / 1000)
            collector.commit()
    assert len(allocated) == 5 and all(event.closed for event in allocated)
    assert collector.events == ()
    assert collector.committed_count == 1000
    summary = collector.summary(frame_times)
    assert summary["warmup_frames"] == 1 and summary["frames"] == 999
    assert summary["stage_ms"] == pytest.approx(
        {"pre": 501, "infer": 2, "post": 3, "encode": 4, "cpu": 1}
    )
    assert summary["processing_fps"] == pytest.approx(50.0)
    assert summary["min_frame_ms"] == summary["max_frame_ms"] == 20.0
    assert collector.summary(frame_times) == summary
    assert synchronizations == 1000


@pytest.mark.parametrize(("frames", "warmup"), [(0, 0), (1, 1), (2, 3)])
def test_short_profiles_do_not_discard_all_their_frames(frames, warmup):
    collector = ProfileCollector(["gpu"], ["gpu"], lambda: None, skip_warmup=warmup)
    frame_times = FrameTimings(warmup)
    times = iter([FakeEvent(1), FakeEvent(3)])
    with collector.capture(lambda: next(times)):
        for _ in range(frames):
            collector.commit()
            frame_times.record(0.01)
    summary = collector.summary(frame_times)
    assert (summary["frames"], summary["warmup_frames"]) == (frames, 0)
    assert summary["stage_ms"] == ({"gpu": 2} if frames else {})


@pytest.mark.parametrize(
    "failure", ["allocation", "frame", "synchronize", "elapsed", "after commit"]
)
def test_event_cleanup_does_not_require_a_completed_frame_or_summary(failure):
    allocated = []

    def fail_at(point):
        if failure == point:
            raise RuntimeError(point)

    class Event(FakeEvent):
        def elapsed_time(self, end_event):
            fail_at("elapsed")
            return super().elapsed_time(end_event)

    def create_event():
        if len(allocated) == 2:
            fail_at("allocation")
        event = Event()
        allocated.append(event)
        return event

    collector = ProfileCollector(["a", "b"], ["a", "b"], lambda: fail_at("synchronize"))
    with pytest.raises(RuntimeError, match=failure), collector.capture(create_event):
        fail_at("frame")
        collector.commit()
        fail_at("after commit")
    assert len(allocated) == (2 if failure == "allocation" else 3)
    assert all(event.closed for event in allocated)
    assert collector.committed_count == (1 if failure == "after commit" else 0)


def test_cleanup_error_does_not_hide_frame_error():
    class BrokenClose(FakeEvent):
        def close(self):
            super().close()
            raise RuntimeError("close failed")

    events = [FakeEvent(), BrokenClose()]
    pool = iter(events)
    collector = ProfileCollector(["gpu"], ["gpu"], lambda: None)
    with (
        pytest.raises(RuntimeError, match="frame failed") as error,
        collector.capture(lambda: next(pool)),
    ):
        raise RuntimeError("frame failed")
    assert all(event.closed for event in events)
    assert "close failed" in error.value.__notes__[0]


def single_frame_collector() -> tuple[ProfileCollector, FrameTimings]:
    collector = ProfileCollector(
        ["TRT inference"],
        gpu_stages=["TRT inference"],
        synchronize=lambda: None,
        skip_warmup=0,
    )
    events = iter([FakeEvent(1.0), FakeEvent(3.0)])
    with collector.capture(lambda: next(events)):
        collector.commit()
    frame_times = FrameTimings(0)
    frame_times.record(0.01)
    return collector, frame_times


def test_profile_report_normalizes_stage_names(tmp_path: Path) -> None:
    collector, frame_times = single_frame_collector()
    output_path = tmp_path / "profile.json"

    write_profile_report(
        output_path,
        collector=collector,
        gpu_name="Fake GPU",
        output_size=(2560, 1440),
        video_info=VideoMetadata(1280, 720, 24.0, "24/1", 1),
        engine_path=Path("model.engine"),
        input_path=Path("input.mp4"),
        media_output_path=Path("output.mp4"),
        frame_times=frame_times,
        wall_total_sec=0.02,
        stage_key_map={"TRT inference": "trt"},
    )

    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["stage_ms"] == {"trt": 2.0}
    assert report["throughput_fps"] == 50.0
    assert report["gpu_peak_mem_mb"] is None


def test_profile_table_uses_the_requested_human_output_stream() -> None:
    collector, frame_times = single_frame_collector()
    output = io.StringIO()

    collector.print_table(1280, 720, 2560, 1440, frame_times, output=output)

    assert "Profiling: 1 frames" in output.getvalue()
    assert "TRT inference" in output.getvalue()
