"""Input checks that must run before any native GPU initialization."""

import json
import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from tests.gpu.sdr_fixtures import make_multigop_clip, make_trimmed_mp4, make_truncated_clips
from trtvideo.pipelines.config import PipelineError, ProcessConfig
from trtvideo.pipelines.nvcodec import NvcodecPipeline
from trtvideo.video.nvcodec.encoder import format_nvenc_fps, gop_size_for_one_second
from trtvideo.video.probe import (
    VideoProbeError,
    last_frame_end,
    probe_video,
    validate_decoded_start,
)
from trtvideo.video.sequence import check_sequence

pytestmark = pytest.mark.docker


def _clip(path: Path, *options: str, rate: str = "25", codec: str = "libx264") -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s=320x192:r={rate}:d=1",
            "-c:v",
            codec,
            "-bf",
            "0",
            *options,
            path,
        ],
        check=True,
    )


@pytest.mark.parametrize("default", [0, 1])
def test_ambiguous_video_rejected_before_inference(tmp_path, default):
    source = tmp_path / "two.mp4"
    _clip(
        source,
        "-map",
        "0:v",
        "-map",
        "0:v",
        "-disposition:v:0",
        str(1 - default),
        "-disposition:v:1",
        str(default),
    )
    _assert_rejected(source, "exactly one video track")


def test_interlaced_sdr_rejected_before_inference(tmp_path):
    source = tmp_path / "interlaced.mp4"
    _clip(
        source, "-vf", "tinterlace=interleave_top", "-flags", "+ilme+ildct", "-x264-params", "tff=1"
    )
    assert probe_video(source).field_order == "tt"
    _assert_rejected(source, "Interlaced SDR")


@pytest.mark.parametrize("codec", ["h264", "hevc"])
@pytest.mark.parametrize("second", ["320x192", "448x256", "256x160"])
def test_sdr_checks_repeated_sequence_headers_before_nvdec(tmp_path, codec, second):
    source = tmp_path / "joined.mkv"
    parts = [tmp_path / "first.ts", tmp_path / "second.ts"]
    encoder = (
        ["libx264"]
        if codec == "h264"
        else ["libx265", "-x265-params", "pools=none:frame-threads=1:log-level=error"]
    )
    for i, size in enumerate(("320x192", second)):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=s={size}:r=25:d=0.4",
                "-c:v",
                *encoder,
                "-bf",
                "0",
                "-muxdelay",
                "0",
                "-output_ts_offset",
                str(i * 0.4),
                parts[i],
            ],
            check=True,
        )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            f"concat:{parts[0]}|{parts[1]}",
            "-map",
            "0:v",
            "-c",
            "copy",
            source,
        ],
        check=True,
    )
    if second == "320x192":
        check_sequence(source, codec)
    else:
        _assert_rejected(source, "Changing .* sequence parameters")


def _assert_rejected(source: Path, reason: str) -> None:
    engine, output = source.with_suffix(".engine"), source.with_name("out.mp4")
    engine.touch()
    output.write_bytes(b"previous")
    config = ProcessConfig(engine, source, output, max_frames=1, quiet=True)
    with pytest.raises(PipelineError, match=reason):
        NvcodecPipeline(config).run()
    assert output.read_bytes() == b"previous"


def test_vfr_rate_control_uses_average_not_timestamp_grid(tmp_path):
    source = tmp_path / "jitter.mp4"
    _clip(
        source,
        "-vf",
        r"settb=1/1000,setpts=PTS+mod(N\,2)*11",
        "-fps_mode",
        "passthrough",
        "-enc_time_base",
        "1:1000",
    )
    info = probe_video(source)
    assert info.nb_frames == 25
    assert format_nvenc_fps(info.fps_str) == "25"
    assert gop_size_for_one_second(info.fps_str) == 25


@pytest.mark.parametrize(
    "suffix, codec, count, clock",
    [("ts", "libx264", 8, Fraction(1, 90000)), ("avi", "ffv1", 9, Fraction(1001, 24000))],
)
def test_last_packet_seek_with_fractional_microseconds(tmp_path, suffix, codec, count, clock):
    source = tmp_path / f"fractional.{suffix}"
    options = (
        ["-avoid_negative_ts", "disabled", "-output_ts_offset", "-1", "-muxdelay", "0"]
        if suffix == "ts"
        else []
    )
    _clip(source, "-g", "1", "-frames:v", str(count), *options, rate="24000/1001", codec=codec)
    info = probe_video(source)
    assert info.time_base == clock
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "packet=pts,duration", "-of", "json", source]
    )
    packets = json.loads(raw)["packets"]
    assert len(packets) == count
    last = max(packets, key=lambda packet: packet["pts"])
    pts = last["pts"]
    assert (pts < 0) == (suffix == "ts")
    # In both fixtures the nearest microsecond lies just after the final keyframe.
    exact = pts * clock
    assert Fraction(f"{float(exact):.6f}") > exact
    assert last_frame_end(source, info, pts) == pts + last["duration"]


def test_truncated_mp4_does_not_stretch_last_decoded_frame(tmp_path):
    for path in make_truncated_clips(tmp_path):
        info = probe_video(path)
        check_sequence(path, info.codec_name)
        assert info.nb_frames == 12
        step = Fraction(1, 24) / info.time_base
        assert step.denominator == 1
        with pytest.raises(VideoProbeError, match="Incomplete|Corrupt|packets|EOF"):
            last_frame_end(path, info, int(step * 7), decoded_frames=8)


def test_bad_header_count_alone_does_not_fail_intact_stream(tmp_path):
    path = tmp_path / "intact.mp4"
    _clip(path)
    info = replace(probe_video(path), nb_frames=26)
    last = int(Fraction(24, 25) / info.time_base)
    assert last_frame_end(path, info, last, decoded_frames=25) == info.duration_ts
    with pytest.raises(VideoProbeError, match="frame count"):
        last_frame_end(path, info, last, decoded_frames=24)


def _display_timing(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-show_entries",
            "packet=pts,duration,flags:frame=pts",
            "-of",
            "json",
            path,
        ]
    )
    rows = json.loads(raw)["packets_and_frames"]
    packets = [row for row in rows if row["type"] == "packet"]
    visible = [packet for packet in packets if "D" not in packet["flags"]]
    pts = [row["pts"] for row in rows if row["type"] == "frame"]
    assert sorted(packet["pts"] for packet in visible) == pts
    last = max(visible, key=lambda packet: packet["pts"])
    return pts, [packet["pts"] for packet in visible], len(packets), pts[-1] + last["duration"]


@pytest.mark.parametrize("discarded,bframes", [(0, 0), (6, 0), (24, 0), (24, 3)])
def test_mp4_edit_list_matches_displayed_frames(tmp_path, discarded, bframes):
    source = tmp_path / "full.mp4"
    make_multigop_clip(source, 2, "-g", "48", "-sc_threshold", "0", "-bf", str(bframes))
    path = source
    if discarded:
        path = tmp_path / "trim.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(discarded / 24), "-i", source, "-c", "copy", path],
            check=True,
        )

    pts, visible, packet_count, _ = _display_timing(path)
    info = probe_video(path)
    assert info.nb_frames == packet_count == 48
    if bframes:
        assert visible != pts
    expected = [Fraction(i, 24) for i in range(48 - discarded)]
    assert [tick * info.time_base for tick in pts] == expected

    # Force the packet check even when the stream header has the right start.
    validate_decoded_start(path, replace(info, start_pts=None), pts[0])
    with pytest.raises(VideoProbeError, match="expected first video PTS 0"):
        validate_decoded_start(path, info, pts[1])
    end = last_frame_end(path, info, pts[-1], decoded_frames=len(pts))
    assert end * info.time_base == Fraction(len(pts), 24)
    with pytest.raises(VideoProbeError, match="frame count"):
        last_frame_end(path, info, pts[-1], decoded_frames=len(pts) - 1)
    with pytest.raises(VideoProbeError, match="EOF"):
        last_frame_end(path, info, pts[-2], decoded_frames=len(pts) - 1)


@pytest.mark.parametrize(
    "rate, start, options, hevc",
    [
        ("24000/1001", "1.0", (), False),
        ("24000/1001", "1.0", (), True),
        ("30000/1001", "0.25", (), False),
        ("30", "0.25", (), False),
        ("25", "0.10", (), False),
        ("24", "0.375", (), False),
        ("24", "0.3751", (), False),
        ("24", "0.25", ("-t", "1.0"), False),
    ],
)
def test_mp4_edit_list_ends_at_last_displayed_packet(tmp_path, rate, start, options, hevc):
    path = tmp_path / "cut.mp4"
    make_trimmed_mp4(path, rate, start, *options, hevc=hevc)
    info = probe_video(path)
    pts, _, packet_count, end = _display_timing(path)
    assert len(pts) < packet_count == info.nb_frames
    assert last_frame_end(path, info, pts[-1], decoded_frames=len(pts)) == end


def test_detects_missing_leading_gop_with_b_frames(tmp_path):
    path = tmp_path / "two-gops.mkv"
    _clip(path, "-bf", "3", "-g", "12", "-sc_threshold", "0")
    info = probe_video(path)
    assert info.start_pts == 0
    validate_decoded_start(path, info, 0)
    with pytest.raises(VideoProbeError, match="expected first video PTS 0"):
        validate_decoded_start(path, info, 480)


def test_matroska_long_audio_cannot_supply_video_duration(tmp_path):
    path = tmp_path / "short.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=128x72:r=25:d=0.2",
            "-f",
            "lavfi",
            "-i",
            "sine=d=3",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-c:a",
            "aac",
            path,
        ],
        check=True,
    )
    info = probe_video(path)
    # AAC priming can shift the first video packet even with a zero stream start.
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-show_entries",
            "packet=pts",
            "-of",
            "csv=p=0",
            path,
        ]
    )
    pts = [int(value) for value in raw.splitlines()]
    assert len(pts) == 5 and info.time_base == Fraction(1, 1000)
    validate_decoded_start(path, info, pts[0])
    assert last_frame_end(path, info, pts[-1], decoded_frames=5) == pts[0] + 200
