"""Finite files with identical packets and different Matroska duration metadata."""

import json
import subprocess
from fractions import Fraction
from pathlib import Path


def make_matroska_pair(root: Path) -> tuple[Path, Path]:
    regular, live = root / "regular.mkv", root / "no-duration.mkv"
    # Drop frames 7 and 23: a seven-frame cut and the final frame both follow
    # irregular intervals. AAC at 32 kHz has exact 32 ms packets on the MKV clock.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x192:rate=25:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=sample_rate=32000:duration=1.28",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            r"select=not(eq(n\,7)+eq(n\,23)),"
            "setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-g",
            "8",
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
            "-flags",
            "+global_header",
            "-f",
            "tee",
            f"[f=matroska]{regular.name}|[f=matroska:live=1]{live.name}",
        ],
        cwd=root,
        check=True,
    )
    # The checks and GPU images ship different FFmpeg versions. Verify the
    # missing fields where each fixture was actually muxed, not just in CI.
    for path in (regular, live):
        raw = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames,duration_ts,codec_name,pix_fmt,color_range,"
                    "color_space,color_transfer,color_primaries:format=duration",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )
        video = raw["streams"][0]
        assert video["codec_name"] == "h264" and video["pix_fmt"] == "yuv420p", (path, raw)
        assert video.get("color_range") == "tv", (path, raw)
        for field in ("color_space", "color_transfer", "color_primaries"):
            assert video.get(field) == "bt709", (path, raw)
        assert video.get("nb_frames") in (None, "N/A"), (path, raw)
        assert video.get("duration_ts") in (None, "N/A"), (path, raw)
        duration = raw["format"].get("duration")
        if path == live:
            assert duration in (None, "N/A"), (path, raw)
        else:
            assert duration not in (None, "N/A") and Fraction(duration) > 1, (path, raw)
    return regular, live
