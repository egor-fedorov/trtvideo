"""Generate tagged H.264 inputs without importing a GPU runtime."""

import subprocess
from pathlib import Path

from trtvideo.video.probe import probe_video

_BT709 = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"


def _check_source(path: Path, *, full: bool) -> None:
    info = probe_video(path)
    assert (info.codec_name, info.pix_fmt, info.color_range) == (
        "h264",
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
