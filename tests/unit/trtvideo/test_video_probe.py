import json
import signal
from dataclasses import dataclass
from fractions import Fraction
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest

import trtvideo.video.probe as video_probe
from trtvideo.video.metadata import ContainerMetadata, VideoMetadata
from trtvideo.video.probe import VideoProbeError


@dataclass
class FakeCompletedProcess:
    returncode: int
    stdout: str
    stderr: str = ""


@pytest.mark.parametrize("duration", [None, 0, -1])
def test_clip_requires_verifiable_subtitle_duration(monkeypatch, duration):
    packet = {"stream_index": 1, "pts": 0, "duration": duration}
    monkeypatch.setattr(video_probe, "_subtitle_packets", lambda path: [packet])
    container = ContainerMetadata(subtitle_clocks=((1, Fraction(1, 1000)),))
    with pytest.raises(VideoProbeError, match="subtitle packet timing"):
        video_probe.last_subtitle_end(Path("clip.mkv"), container)


def test_subtitle_end_uses_each_tracks_own_clock(monkeypatch):
    packets = [
        {"stream_index": 2, "pts": 10, "duration": 8},
        {"stream_index": 4, "pts": 150, "duration": 1},
    ]
    monkeypatch.setattr(video_probe, "_subtitle_packets", lambda path: packets)
    container = ContainerMetadata(subtitle_clocks=((2, Fraction(1, 100)), (4, Fraction(1, 1000))))
    assert video_probe.last_subtitle_end(Path("clip.mkv"), container) == Fraction(18, 100)


def _ffprobe_payload(*, stream_bit_rate: str | None, format_bit_rate: str | None) -> str:
    stream = {
        "codec_type": "video",
        "width": 1280,
        "height": 720,
        "r_frame_rate": "60000/1001",
        "nb_frames": "120",
        "pix_fmt": "yuv420p",
        "color_range": "tv",
        "color_space": "bt709",
        "color_transfer": "bt709",
        "color_primaries": "bt709",
    }
    if stream_bit_rate is not None:
        stream["bit_rate"] = stream_bit_rate

    payload: dict[str, Any] = {"streams": [stream], "format": {}}
    if format_bit_rate is not None:
        payload["format"]["bit_rate"] = format_bit_rate
    return json.dumps(payload)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("N/A", None),
        ("0", None),
        ("-1", None),
        ("12345", 12345),
    ],
)
def test_parse_optional_int(value: object, expected: int | None) -> None:
    assert video_probe._parse_optional_int(value) == expected


@pytest.mark.parametrize("timing", [{}, {"nb_frames": "N/A", "duration_ts": "N/A"}])
def test_unknown_count_and_duration_preserve_video_clock(timing: dict[str, str]) -> None:
    info = video_probe._video_metadata(
        {
            "width": 320,
            "height": 192,
            "start_pts": 40,
            "time_base": "1/1000",
            "r_frame_rate": "25/1",
            **timing,
        },
        None,
    )
    assert info.nb_frames == 0
    assert info.duration_ts is None
    assert info.start_pts == 40
    assert info.time_base == Fraction(1, 1000)


def test_probe_video_prefers_video_stream_bitrate(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*_args: object, **_kwargs: object) -> FakeCompletedProcess:
        return FakeCompletedProcess(
            returncode=0,
            stdout=_ffprobe_payload(stream_bit_rate="4100000", format_bit_rate="4500000"),
        )

    monkeypatch.setattr(video_probe.subprocess, "run", fake_run)

    info = video_probe.probe_video("input.mp4")

    assert isinstance(info, VideoMetadata)
    assert info.width == 1280
    assert info.height == 720
    assert info.fps == pytest.approx(59.94005994)
    assert info.nb_frames == 120
    assert info.video_bit_rate == 4_100_000
    assert info.container_bit_rate == 4_500_000


def test_probe_video_keeps_container_bitrate_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(*_args: object, **_kwargs: object) -> FakeCompletedProcess:
        return FakeCompletedProcess(
            returncode=0,
            stdout=_ffprobe_payload(stream_bit_rate=None, format_bit_rate="4500000"),
        )

    monkeypatch.setattr(video_probe.subprocess, "run", fake_run)

    info = video_probe.probe_video("input.mp4")

    assert info.video_bit_rate is None
    assert info.container_bit_rate == 4_500_000


@pytest.mark.parametrize(
    "extra_stream,chapters,video,fmt,path,expected",
    [
        (None, [], {}, {}, "in.MP4", True),
        ({"codec_type": "audio"}, [], {}, {}, "in.mp4", False),
        ({"codec_type": "video", "disposition": {"attached_pic": 1}}, [], {}, {}, "in.mp4", False),
        (None, [{"id": 0}], {}, {}, "in.mp4", False),
        (None, None, {}, {}, "in.mp4", False),
        (None, [], {"sample_aspect_ratio": "4:3"}, {}, "in.mp4", False),
        (None, [], {"codec_name": "hevc"}, {}, "in.mp4", False),
        (None, [], {"tags": {"timecode": "00:00:00:00"}}, {}, "in.mp4", False),
        (None, [], {}, {"tags": {"title": "Keep me"}}, "in.mp4", False),
        (None, [], {}, {"format_name": "matroska,webm"}, "in.mp4", False),
        (None, [], {}, {}, "in.mov", False),
    ],
)
def test_packet_copy_candidate_requires_confirmed_plain_mp4(
    monkeypatch, extra_stream, chapters, video, fmt, path, expected
):
    payload = json.loads(_ffprobe_payload(stream_bit_rate=None, format_bit_rate=None))
    payload["streams"][0].update(
        {"codec_name": "h264", "disposition": {"attached_pic": 0}, **video}
    )
    payload["format"].update({"format_name": "mov,mp4,m4a,3gp,3g2,mj2", **fmt})
    if extra_stream is not None:
        payload["streams"].append(extra_stream)
    if chapters is not None:
        payload["chapters"] = chapters
    monkeypatch.setattr(
        video_probe.subprocess,
        "run",
        lambda *_a, **_kw: FakeCompletedProcess(0, json.dumps(payload)),
    )
    info = video_probe.probe_video(path)
    assert info.mp4_copy_candidate is expected
    assert info.is_mp4_family is ("mp4" in payload["format"]["format_name"].split(","))


def test_probe_video_raises_when_ffprobe_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*_args: object, **_kwargs: object) -> FakeCompletedProcess:
        return FakeCompletedProcess(returncode=1, stdout="", stderr="bad input")

    monkeypatch.setattr(video_probe.subprocess, "run", fake_run)

    with pytest.raises(VideoProbeError, match="FFprobe failed: bad input"):
        video_probe.probe_video("missing.mp4")


@pytest.mark.parametrize("default", [0, 1])
def test_rejects_multiple_video_tracks_regardless_of_default(monkeypatch, default):
    streams = [
        {"codec_type": "video", "disposition": {"default": flag}} for flag in (default, 1 - default)
    ]
    monkeypatch.setattr(
        video_probe.subprocess,
        "run",
        lambda *a, **kw: FakeCompletedProcess(0, json.dumps({"streams": streams})),
    )
    with pytest.raises(VideoProbeError, match="exactly one video track"):
        video_probe.probe_video("multi.mp4")


@pytest.mark.parametrize(
    "average, grid, expected",
    [
        ("25/1", "2000/1", "25/1"),
        ("30000/1001", "30/1", "30000/1001"),
        ("1/2", "25/1", "1/2"),
        ("0/0", "24/1", "24/1"),
        ("N/A", "25/1", "25/1"),
        ("NaN", "24/1", "24/1"),
        ("-1/1", "25/1", "25/1"),
    ],
)
def test_encoder_rate_prefers_valid_average(average, grid, expected):
    info = video_probe._video_metadata(
        {"width": 320, "height": 192, "avg_frame_rate": average, "r_frame_rate": grid}, None
    )
    assert info.fps_str == expected
    assert info.fps == float(Fraction(expected))


@pytest.mark.parametrize("value", [None, "0/0", "0/1", "inf", "1/0", "2147483648/1"])
def test_rejects_unusable_encoder_rates(value):
    with pytest.raises(VideoProbeError, match="frame rate"):
        video_probe._video_metadata(
            {"width": 320, "height": 192, "avg_frame_rate": "0/0", "r_frame_rate": value}, None
        )


def test_probe_video_rejects_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        video_probe.subprocess,
        "run",
        lambda *_args, **_kwargs: FakeCompletedProcess(returncode=0, stdout="not-json"),
    )

    with pytest.raises(VideoProbeError, match="invalid JSON"):
        video_probe.probe_video("input.mp4")


@pytest.mark.parametrize("cover_first", [False, True])
def test_probe_skips_attached_picture_and_keeps_real_stream_metadata(monkeypatch, cover_first):
    payload = json.loads(_ffprobe_payload(stream_bit_rate="4100000", format_bit_rate=None))
    payload["streams"].insert(
        0 if cover_first else 1,
        {
            "codec_type": "video",
            "disposition": {"attached_pic": 1},
            "r_frame_rate": "0/0",
            "width": 64,
            "height": 64,
        },
    )
    monkeypatch.setattr(
        video_probe.subprocess, "run", lambda *a, **kw: FakeCompletedProcess(0, json.dumps(payload))
    )
    info = video_probe.probe_video("movie.mp4")
    assert (info.width, info.height, info.nb_frames, info.video_bit_rate) == (
        1280,
        720,
        120,
        4100000,
    )
    assert not info.mp4_copy_candidate


@pytest.mark.parametrize(
    "extra", [[], [{"codec_type": "video", "disposition": {"attached_pic": 1}}]]
)
def test_probe_video_requires_a_video_stream(monkeypatch: pytest.MonkeyPatch, extra) -> None:
    monkeypatch.setattr(
        video_probe.subprocess,
        "run",
        lambda *_args, **_kwargs: FakeCompletedProcess(
            returncode=0,
            stdout=json.dumps({"streams": [{"codec_type": "audio"}, *extra]}),
        ),
    )

    with pytest.raises(VideoProbeError, match="No video stream found"):
        video_probe.probe_video("audio-only.mkv")


def test_trusted_clock_keeps_long_final_vfr_hold_without_scanning(monkeypatch):
    def unexpected_probe(*args, **kwargs):
        pytest.fail("matching header and decoder should not need a packet scan")

    monkeypatch.setattr(video_probe.subprocess, "run", unexpected_probe)
    monkeypatch.setattr(video_probe.subprocess, "Popen", unexpected_probe)
    info = VideoMetadata(
        320, 192, 1, "1/1", 3, start_pts=50, duration_ts=3000, time_base=Fraction(1, 1000)
    )
    path = Path("long-hold.mp4")
    video_probe.validate_decoded_start(path, info, 50)
    assert video_probe.last_frame_end(path, info, 130, decoded_frames=3) == 3050


def _mock_packet_probe(monkeypatch, rows, *, status=0, error=""):
    process = MagicMock(stdout=StringIO(rows))
    process.__enter__.return_value = process
    process.wait.return_value = status

    def run(command, *, stdout, stderr, text):
        assert command[command.index("-select_streams") + 1] == "V:0"
        assert command[command.index("-of") + 1] == "csv=p=0"
        stderr.write(error.encode())
        return process

    probe = Mock(side_effect=run)
    monkeypatch.setattr(video_probe.subprocess, "Popen", probe)
    return probe, process


def test_first_pts_uses_visible_reorder_window_from_start(monkeypatch):
    rows = "-40,40,_D\n" * 24 + "120,40,K_\n80,40,__\n-80,40,_D\n40,40,__\n"
    # A corrupt packet past the visible prefix must not trigger a scan to EOF.
    rows += "160,40,__\n" * 13 + "200,40,__C\n"
    probe, process = _mock_packet_probe(monkeypatch, rows, status=-signal.SIGKILL)
    info = VideoMetadata(320, 192, 25, "25/1", 0, start_pts=0, time_base=Fraction(1, 1000))
    with pytest.raises(VideoProbeError, match="expected first video PTS 40"):
        video_probe.validate_decoded_start(Path("trim.mp4"), info, 120)
    probe.assert_called_once()
    assert "-read_intervals" not in probe.call_args.args[0]
    process.kill.assert_called_once_with()
    process.wait.assert_called_once_with()


@pytest.mark.parametrize("phase", ["read", "wait"])
def test_packet_probe_stops_child_on_interruption(monkeypatch, phase):
    _, process = _mock_packet_probe(monkeypatch, "0,40,K_\n")
    if phase == "read":
        process.stdout = MagicMock()
        process.stdout.__iter__.side_effect = SystemExit(143)
    else:
        process.wait.side_effect = SystemExit(143)
    with pytest.raises(SystemExit, match="143"):
        video_probe._first_packet_pts(Path("trim.mp4"))
    process.kill.assert_called_once_with()
    process.__exit__.assert_called_once()


@pytest.mark.parametrize("rows", ["", "-40,40,KD_\n" * 20, "N/A,40,__\n"])
def test_first_pts_requires_a_visible_timestamp(monkeypatch, rows):
    _mock_packet_probe(monkeypatch, rows)
    with pytest.raises(VideoProbeError, match="no presentation timestamps"):
        video_probe._first_packet_pts(Path("untimed.mp4"))


def test_matroska_uses_last_display_packet_even_with_inferred_duration(monkeypatch):
    payload = json.loads(_ffprobe_payload(stream_bit_rate=None, format_bit_rate=None))
    payload["format"]["format_name"] = "matroska,webm"
    payload["streams"][0].update(start_pts=0, duration_ts=3023, nb_frames="3", time_base="1/1000")
    monkeypatch.setattr(
        video_probe.subprocess, "run", lambda *a, **kw: FakeCompletedProcess(0, json.dumps(payload))
    )
    probe, _ = _mock_packet_probe(monkeypatch, "0,40,K_\n80,40,__\n40,20,__\n120,N/A,_D\n")
    path = Path("mislabeled.mp4")
    info = video_probe.probe_video(path)
    assert video_probe.last_frame_end(path, info, 80, decoded_frames=3) == 120
    command = probe.call_args.args[0]
    assert command[command.index("-read_intervals") + 1] == "0.080000%"


def test_suspect_count_checks_visible_packets_and_end_in_one_scan(monkeypatch):
    rows = "-40,40,KD_\n0,40,___,\n\n80,40,___\n40,20,___\n120,N/A,_D_\n"
    probe, process = _mock_packet_probe(monkeypatch, rows)
    info = VideoMetadata(
        320, 192, 25, "25/1", 5, start_pts=0, duration_ts=120, time_base=Fraction(1, 1000)
    )
    assert video_probe.last_frame_end(Path("trim.mp4"), info, 80, decoded_frames=3) == 120
    probe.assert_called_once()
    assert "-read_intervals" not in probe.call_args.args[0]
    process.kill.assert_not_called()
    process.wait.assert_called_once_with()


@pytest.mark.parametrize("delta", [0, 1, 39])
def test_mp4_preroll_uses_display_end_not_rounded_header(monkeypatch, delta):
    rows = "-40,40,KD_\n0,40,___\n80,40,___\n40,15,___\n"
    probe, _ = _mock_packet_probe(monkeypatch, rows)
    info = VideoMetadata(
        320,
        192,
        25,
        "25/1",
        4,
        start_pts=0,
        duration_ts=120 + delta,
        time_base=Fraction(1, 1000),
        is_mp4_family=True,
    )
    assert video_probe.last_frame_end(Path("clip"), info, 80, decoded_frames=3) == 120
    probe.assert_called_once()
    assert "-read_intervals" not in probe.call_args.args[0]


@pytest.mark.parametrize(
    "mp4, declared, discarded, delta, decoded",
    [
        (True, 4, 1, -1, 3),  # Header ends before the visible stream.
        (True, 4, 1, 40, 3),  # A whole frame is unaccounted for.
        (True, 4, 0, 1, 3),
        (True, 5, 1, 1, 3),  # Discard does not explain all missing packets.
        (True, 4, 1, 1, 2),  # A visible frame was lost.
        (False, 4, 1, 1, 3),
    ],
)
def test_unexplained_end_mismatch_is_not_mp4_preroll(
    monkeypatch, mp4, declared, discarded, delta, decoded
):
    rows = "-40,40,KD_\n" * discarded + "0,40,___\n80,40,___\n40,40,___\n"
    _mock_packet_probe(monkeypatch, rows)
    info = VideoMetadata(
        320,
        192,
        25,
        "25/1",
        declared,
        start_pts=0,
        duration_ts=120 + delta,
        time_base=Fraction(1, 1000),
        is_mp4_family=mp4,
    )
    with pytest.raises(VideoProbeError, match="Incomplete video|frame count"):
        video_probe.last_frame_end(Path("clip.mp4"), info, 80, decoded_frames=decoded)


@pytest.mark.parametrize(
    "rows, status, error, message",
    [
        ("80,40,__\n", 0, "partial file", "partial file"),
        ("80,40,__\n", 1, "", "Cannot verify"),
        ("80,40,__\n", -signal.SIGKILL, "", "Cannot verify"),
        ("80,40\n", 0, "", "Cannot verify"),
        ("80,40,__C\n", 0, "", "Corrupt"),
        ("-40,40,KDC\n80,40,___\n", 0, "", "Corrupt"),
        ("80,40,__\n120,40,__\n", 0, "", "EOF"),
        ("80,N/A,__\n", 0, "", "duration"),
        ("80,20,__\n", 0, "", "Incomplete video"),
        ("40,40,__\n80,40,__\n", 0, "", "frame count"),
        ("", 0, "", "EOF"),
    ],
)
def test_suspect_count_rejects_unconfirmed_video(monkeypatch, rows, status, error, message):
    _mock_packet_probe(monkeypatch, rows, status=status, error=error)
    info = VideoMetadata(
        320, 192, 25, "25/1", 2, start_pts=80, duration_ts=40, time_base=Fraction(1, 1000)
    )
    with pytest.raises(VideoProbeError, match=message):
        video_probe.last_frame_end(Path("source.mp4"), info, 80, decoded_frames=1)
