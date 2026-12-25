import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from trtvideo.pipelines.config import ProcessConfig
from trtvideo.pipelines.nvcodec import NvcodecPipeline
from trtvideo.video.metadata import VideoMetadata
from trtvideo.video.nvcodec.decoder import iter_locked_decode_frames
from trtvideo.video.probe import VideoProbeError


def test_decode_batch_is_released_before_fetching_the_next_batch() -> None:
    events: list[str] = []
    batches = iter([[1, 2], [3], []])

    def fetch(batch_size: int) -> list[int]:
        events.append(f"fetch:{batch_size}")
        return next(batches)

    def release() -> None:
        events.append("release")

    frames = iter_locked_decode_frames(fetch, batch_size=2, release_batch=release)

    assert next(frames) == 1
    events.append("processed:1")
    assert next(frames) == 2
    events.append("processed:2")
    assert next(frames) == 3

    assert events == [
        "fetch:2",
        "processed:1",
        "processed:2",
        "release",
        "fetch:2",
    ]


def test_closing_decode_iterator_releases_current_batch() -> None:
    releases = 0

    def release() -> None:
        nonlocal releases
        releases += 1

    frames = iter_locked_decode_frames(
        lambda _batch_size: [1, 2],
        batch_size=2,
        release_batch=release,
    )

    assert next(frames) == 1
    frames.close()

    assert releases == 1


def test_unlimited_iterator_consumes_all_batches() -> None:
    batches = iter([[1, 2], [3], []])
    releases = 0

    def release() -> None:
        nonlocal releases
        releases += 1

    frames = iter_locked_decode_frames(
        lambda _batch_size: next(batches),
        batch_size=2,
        release_batch=release,
    )

    assert list(frames) == [1, 2, 3]
    assert releases == 2


@pytest.mark.parametrize("outcome", ["eof", "limit", "bad_start", "decode_error"])
def test_matroska_retries_only_before_first_frame(tmp_path, monkeypatch, outcome):
    pipeline = NvcodecPipeline(
        ProcessConfig(tmp_path / "engine", tmp_path / "input", tmp_path / "output.mp4")
    )
    pipeline._info = VideoMetadata(
        320, 192, 24, "24/1", 0, start_pts=40, codec_name="h264", is_matroska=True
    )
    monkeypatch.setattr("trtvideo.video.probe._first_packet_pts", lambda path: 40)
    calls = Mock()
    pipeline._runtime_engine = SimpleNamespace(stream_handle=17, synchronize=calls.sync)
    pipeline._decoder = calls.threaded

    def frame(pts):
        return SimpleNamespace(getPTS=lambda: pts)

    calls.threaded.get_batch_frames.return_value = [frame(540)]
    calls.sequential.Decode.side_effect = [
        [],
        [frame(540 if outcome == "bad_start" else 40)],
        RuntimeError("packet failed") if outcome == "decode_error" else [frame(82)],
        [frame(123)],
    ]

    class Demuxer:
        def __iter__(self):
            return iter([1, 2, 3])

        def GetNvCodecId(self):
            return "h264"

    def open_decoder(**kwargs):
        assert calls.mock_calls == [
            call.threaded.get_batch_frames(8),
            call.sync(),
            call.threaded.end(),
        ]
        assert kwargs["cudastream"] == 17 and kwargs["usedevicememory"]
        return calls.sequential

    monkeypatch.setitem(
        sys.modules,
        "PyNvVideoCodec",
        SimpleNamespace(
            CreateDemuxer=lambda filename: Demuxer(),
            CreateDecoder=open_decoder,
            OutputColorType=Mock(),
            PacketData=lambda: "flush",
        ),
    )
    frames = pipeline._decode_frames()
    if outcome == "bad_start":
        with pytest.raises(VideoProbeError, match="expected first video PTS 40"):
            next(frames)
    else:
        assert next(frames).getPTS() == 40
        if outcome == "limit":
            frames.close()
        elif outcome == "decode_error":
            with pytest.raises(RuntimeError, match="packet failed"):
                next(frames)
        else:
            assert [f.getPTS() for f in frames] == [82, 123]

    pipeline._cleanup()
    calls.threaded.end.assert_called_once_with()
    assert calls.sync.call_count == (4 if outcome == "eof" else 2)
    assert (call("flush") in calls.sequential.Decode.call_args_list) == (outcome == "eof")
