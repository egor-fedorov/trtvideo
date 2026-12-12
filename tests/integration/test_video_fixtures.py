"""Verify the GPU suites' actual encoded inputs in the CPU checks image."""

import pytest

from tests.gpu.hdr_fixtures import make_clip
from tests.gpu.sdr_fixtures import make_raw_clip, make_timing_clip
from trtvideo.video.hdr import HLG, PQ, hdr_contract
from trtvideo.video.probe import probe_video

pytestmark = pytest.mark.docker


@pytest.mark.parametrize("full", [True, False])
def test_sdr_fixture(tmp_path, full):
    source = tmp_path / "source.mp4"
    make_raw_clip(source, 128, 96, bytes([128]) * (128 * 96 * 3), full=full)
    assert probe_video(source).nb_frames == 2


@pytest.mark.parametrize("vfr", [True, False])
def test_timing_fixture(tmp_path, vfr):
    source = tmp_path / "timing.mp4"
    make_timing_clip(source, "24" if vfr else "30000/1001", "0", "2", vfr=vfr)
    assert probe_video(source).nb_frames == (72 if vfr else 120)


@pytest.mark.parametrize("transfer", [PQ, HLG])
def test_hdr_fixture(tmp_path, transfer):
    source = tmp_path / "hdr.mp4"
    make_clip(source, transfer, static=transfer == PQ)
    info = probe_video(source)
    assert info.nb_frames == 12
    assert hdr_contract(info, "preserve", "hevc", tmp_path / "out.mp4") is not None
