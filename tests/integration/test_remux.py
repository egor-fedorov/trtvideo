"""Verify the final stream copy with an independent, CPU-encoded replacement track."""

import json
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from trtvideo.video.output import AtomicOutputTransaction, MediaPreservationError, timed_track
from trtvideo.video.output.timed_track import remux_track
from trtvideo.video.probe import probe_video

pytestmark = pytest.mark.docker


def _ffmpeg(*args: str | Path) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", *args], check=True)


def _probe(path: Path, entries: str, *args: str) -> dict:
    return json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", *args, "-show_entries", entries, "-of", "json", path]
        )
    )


@pytest.fixture
def track(tmp_path: Path) -> Path:
    path = tmp_path / "track.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=s=128x72:r=25:d=0.2", "-c:v", "libx264", "-bf", "0", path
    )
    return path


def _copy(track: Path, source: Path, output: Path, end: Fraction | None = None) -> None:
    info = probe_video(source)
    with AtomicOutputTransaction(
        str(source),
        str(output),
        preserve_chapters=end is None,
        track_properties=info.track_properties,
    ) as stage:
        remux_track(
            track,
            source,
            stage,
            start=Fraction(0),
            end=end,
            color_args=[],
            track_properties=info.track_properties,
            source_container=info.container,
        )


def _subtitled(track: Path, tmp_path: Path, stop: str) -> Path:
    source = tmp_path / "subtitled.mkv"
    subtitles = tmp_path / "input.srt"
    subtitles.write_text(
        f"1\n00:00:00,000 --> 00:00:{stop}\nFirst\n\n"
        "2\n00:00:00,100 --> 00:00:00,180\nSecond\n\n"
        "3\n00:00:00,200 --> 00:00:00,300\nNext\n"
    )
    _ffmpeg("-i", track, "-i", subtitles, "-c", "copy", source)
    return source


def test_clip_rejects_an_overlapping_subtitle_before_publication(track, tmp_path):
    source = _subtitled(track, tmp_path, "08,000")
    output = tmp_path / "result.mkv"
    output.write_bytes(b"keep")
    with pytest.raises(MediaPreservationError, match=r"subtitle ends at 8.*--max-frames"):
        _copy(track, source, output, Fraction(1, 5))
    assert output.read_bytes() == b"keep"
    assert not list(tmp_path.glob(".*.partial.*"))

    _copy(track, source, output)
    packets = _probe(output, "packet=pts,duration", "-select_streams", "s")["packets"]
    assert len(packets) == 3 and packets[0]["duration"] == 8000


def test_clip_preserves_subtitles_ending_exactly_on_the_boundary(track, tmp_path):
    source = _subtitled(track, tmp_path, "00,200")
    output = tmp_path / "result.mkv"
    _copy(track, source, output, Fraction(1, 5))
    packets = _probe(output, "packet=pts,duration", "-select_streams", "s")["packets"]
    assert [(p["pts"], p["duration"]) for p in packets] == [(0, 200), (100, 80)]


@pytest.mark.parametrize("ext", ["mp4", "mov", "m4v"])
def test_movie_edit_list_keeps_fractional_audio_offsets(track, tmp_path, ext):
    source, output = tmp_path / "source.mp4", tmp_path / f"result.{ext}"
    _ffmpeg(
        "-i",
        track,
        "-itsoffset",
        "0.031250",
        "-f",
        "lavfi",
        "-i",
        "sine=d=0.1:r=48000",
        "-itsoffset",
        "0.037500",
        "-f",
        "lavfi",
        "-i",
        "sine=d=0.1:r=44100",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:a",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-movie_timescale",
        "7056000",
        source,
    )
    _copy(track, source, output)

    def audio(path, index):
        data = _probe(
            path,
            "stream=time_base:packet=pts,data_hash",
            "-select_streams",
            f"a:{index}",
            "-show_data_hash",
            "sha256",
        )
        base = Fraction(data["streams"][0]["time_base"])
        return [(p["pts"] * base, p["data_hash"]) for p in data["packets"]]

    for index in (0, 1):
        before = audio(source, index)
        assert before and (before[0][0] * 1000).denominator != 1
        assert audio(output, index) == before


def _tagged(track, tmp_path):
    source = tmp_path / "tagged.mkv"
    _ffmpeg(
        "-i",
        track,
        "-metadata",
        "title=Demo",
        "-metadata",
        "comment=Keep this",
        "-metadata",
        "X-CUSTOM=Foobar",
        "-c",
        "copy",
        source,
    )
    return source


@pytest.mark.parametrize("ext", ["mkv", "mp4", "mov"])
def test_global_title_and_comment_survive_container_change(track, tmp_path, ext):
    source = _tagged(track, tmp_path)
    output = tmp_path / f"result.{ext}"
    _copy(track, source, output)
    tags = _probe(output, "format_tags")["format"]["tags"]
    normalized = {k.lower(): v for k, v in tags.items()}
    assert normalized["title"] == "Demo" and normalized["comment"] == "Keep this"


@pytest.mark.parametrize("field, replacement", [("title", ""), ("comment", "Changed")])
def test_lost_global_metadata_aborts_publication(track, tmp_path, monkeypatch, field, replacement):
    source = _tagged(track, tmp_path)
    output = tmp_path / "result.mp4"
    output.write_bytes(b"keep")
    original = timed_track.build_ffmpeg_stream_copy_args

    def lossy_mux(**kwargs):
        return [*original(**kwargs), "-metadata", f"{field}={replacement}"]

    monkeypatch.setattr(timed_track, "build_ffmpeg_stream_copy_args", lossy_mux)
    with pytest.raises(MediaPreservationError, match=f"global {field}"):
        _copy(track, source, output)
    assert output.read_bytes() == b"keep"
    assert not list(tmp_path.glob(".*.partial.*"))
