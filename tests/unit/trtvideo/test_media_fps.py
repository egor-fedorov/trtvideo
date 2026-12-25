"""Frame-rate checks for the live-action clip used by demo and compatibility."""

from subprocess import CompletedProcess
from unittest.mock import Mock

import pytest

from trtvideo.compatibility import input as compatibility
from trtvideo.demo import DemoError
from trtvideo.demo.config import DemoVideoContract
from trtvideo.demo.media import validate_demo_probe
from trtvideo.video.geometry import DEFAULT_GEOMETRY


@pytest.fixture(
    params=[
        pytest.param(("0/0", "24/1", True), id="unknown-average"),
        pytest.param(("24/1", "30/1", True), id="prefer-average"),
        pytest.param(("24000/1001", "24/1", False), id="wrong-average"),
        pytest.param(("0/0", "N/A", False), id="no-valid-rate"),
    ]
)
def live_action_clip(request):
    average, grid, valid = request.param
    video = {
        "codec_type": "video",
        "codec_name": "h264",
        "width": 1280,
        "height": 720,
        "pix_fmt": "yuv420p",
        "color_range": "tv",
        "color_space": "bt709",
        "color_transfer": "bt709",
        "color_primaries": "bt709",
        "has_b_frames": 0,
        "nb_read_frames": "1",
        "avg_frame_rate": average,
        "r_frame_rate": grid,
    }
    probe = {"streams": [video, {"codec_type": "audio"}], "format": {"duration": "0.041667"}}
    return probe, [{"pts": 0, "dts": 0, "flags": "K_"}], valid


def test_demo_frame_rate(live_action_clip):
    probe, packets, valid = live_action_clip
    contract = DemoVideoContract(width=1280, height=720, frames=1)
    if valid:
        assert validate_demo_probe(probe, packets, contract)["fps"] == "24/1"
    else:
        with pytest.raises(DemoError, match="fps: expected 24/1"):
            validate_demo_probe(probe, packets, contract)


def test_prepared_compatibility_frame_rate(live_action_clip, tmp_path, monkeypatch):
    probe, packets, valid = live_action_clip
    request = compatibility.InputPreparation(
        output=tmp_path / "clip.mp4",
        manifest=tmp_path / "clip.json",
        width=1280,
        height=720,
        frames=1,
        source=tmp_path / "in.mp4",
    )
    monkeypatch.setattr(compatibility, "_run_json", Mock(side_effect=[probe, {"packets": packets}]))
    monkeypatch.setattr(compatibility.subprocess, "run", lambda cmd, **_: CompletedProcess(cmd, 0))
    if valid:
        observed = compatibility._validate_prepared_video(request.output, request, DEFAULT_GEOMETRY)
        assert observed["fps"] == "24/1"
    else:
        with pytest.raises(compatibility.CompatibilityInputError, match="fps: expected 24/1"):
            compatibility._validate_prepared_video(request.output, request, DEFAULT_GEOMETRY)
