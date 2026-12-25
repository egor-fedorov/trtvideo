"""Generate tagged H.264 inputs without importing a GPU runtime."""

import json
import subprocess
from pathlib import Path

from trtvideo.video.probe import probe_video

_BT709 = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"


def _check_source(path: Path, *, full: bool, codec: str = "h264") -> None:
    info = probe_video(path)
    assert (info.codec_name, info.pix_fmt, info.color_range) == (
        codec,
        "yuvj420p" if full else "yuv420p",
        "pc" if full else "tv",
    ), info
    assert (info.color_space, info.color_primaries, info.color_transfer) == ("bt709",) * 3, info


def make_raw_clip(path: Path, width: int, height: int, frames: bytes, *, full: bool) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "yuvj420p" if full else "yuv420p",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            "24",
            "-i",
            "pipe:0",
            "-vf",
            _BT709 + (":range=full" if full else ":range=limited"),
            "-c:v",
            "libx264",
            "-qp",
            "0",
            "-bf",
            "0",
            "-color_range",
            "pc" if full else "tv",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            path,
        ],
        input=frames,
        check=True,
    )
    _check_source(path, full=full)


def make_timing_clip(path: Path, rate: str, offset: str, bframes: str, *, vfr: bool) -> None:
    filters = _BT709 + ":range=limited"
    if vfr:
        filters += r",select=lt(n\,48)+not(mod(n\,2)),setsar=4/3"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-itsoffset",
            offset,
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=320x192:rate={rate}:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=sample_rate=44100:duration=4",
            "-vf",
            filters,
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-bf",
            bframes,
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-c:a",
            "aac",
            "-movie_timescale",
            "120000",
            "-metadata:s:v:0",
            "language=ita",
            "-metadata:s:v:0",
            "handler_name=Camera A",
            path,
        ],
        check=True,
    )
    _check_source(path, full=False)


def make_multigop_clip(
    path: Path,
    duration: int,
    *options: str,
    full: bool = False,
    rate: str = "24",
    hevc: bool = False,
) -> None:
    """Keep encoder defaults unless a test needs a particular reordering window."""
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s=320x192:r={rate}:d={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=sample_rate=48000:duration={duration}",
            "-vf",
            _BT709 + (":range=full" if full else ":range=limited"),
            "-c:v",
            "libx265" if hevc else "libx264",
            *(["-x265-params", "pools=1:frame-threads=1:log-level=error"] if hevc else []),
            *options,
            "-color_range",
            "pc" if full else "tv",
            "-c:a",
            "aac",
            path,
        ],
        check=True,
    )
    _check_source(path, full=full, codec="hevc" if hevc else "h264")


def make_trimmed_mp4(
    path: Path, rate: str, start: str, *trim_options: str, hevc: bool = False
) -> None:
    """Stream-copy a cut inside a GOP using FFmpeg's default movie timescale."""
    source = path.with_suffix(".source.mp4")
    make_multigop_clip(source, 3, "-g", "90", "-bf", "3", rate=rate, hevc=hevc)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", start, "-i", source, *trim_options, "-c", "copy", path],
        check=True,
    )


def make_truncated_clips(root: Path) -> tuple[Path, Path]:
    """Keep the faststart index intact, cutting before and inside the ninth packet."""
    source = root / "intact.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x192:r=24:d=0.5",
            "-vf",
            _BT709 + ":range=limited",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-movflags",
            "+faststart",
            source,
        ],
        check=True,
    )
    _check_source(source, full=False)
    packets = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "packet=pos,size", "-of", "json", source]
        )
    )["packets"]
    assert len(packets) == 12
    data = source.read_bytes()
    start = int(packets[8]["pos"])
    boundary, middle = root / "boundary.mp4", root / "middle.mp4"
    boundary.write_bytes(data[:start])
    middle.write_bytes(data[: start + int(packets[8]["size"]) // 2])
    return boundary, middle
