"""Input checks that must run before any native GPU initialization."""

import subprocess
from pathlib import Path

import pytest

from trtvideo.pipelines.config import PipelineError, ProcessConfig
from trtvideo.pipelines.nvcodec import NvcodecPipeline
from trtvideo.video.nvcodec.encoder import format_nvenc_fps, gop_size_for_one_second
from trtvideo.video.probe import probe_video

pytestmark = pytest.mark.docker


def _clip(path: Path, *options: str) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x192:r=25:d=1",
            "-c:v",
            "libx264",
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
