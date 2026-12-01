import sys
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from trtvideo.video.color import ColorContractError
from trtvideo.video.hevc_hdr import StaticHdr
from trtvideo.video.output import MediaPreservationError
from trtvideo.video.output.hdr_track import signal_static_hdr


def packet(pts, duration, *, key=False):
    data = b"\x00\x00\x01\x26\x01a" if key else b"\x00\x00\x01\x02\x01b"
    return SimpleNamespace(
        pts=pts, dts=pts, duration=duration, key=key, bsl_data=data, bsl=len(data)
    )


@pytest.fixture
def hdr_track(monkeypatch, tmp_path):
    demux = MagicMock()
    demux.GetTimebaseNum.return_value = 3
    demux.GetTimebaseDen.return_value = 1000
    muxer = Mock()
    muxer.return_value.Mux.return_value = True
    nvc = SimpleNamespace(
        CreateDemuxer=Mock(return_value=demux),
        FFmpegMuxer=muxer,
        MEDIA_FORMAT=SimpleNamespace(MP4=0),
    )
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", nvc)

    def signal(packets, expected):
        demux.__iter__.return_value = packets
        return signal_static_hdr(
            tmp_path / "source.mp4",
            tmp_path / "signalled.mp4",
            StaticHdr(light=(800, 200)),
            640,
            384,
            Fraction(24),
            expected,
        )

    return signal, muxer


def test_hdr_rewrite_keeps_packet_clock_and_only_changes_random_access_units(hdr_track, tmp_path):
    signal, muxer = hdr_track
    key, following = packet(0, 7, key=True), packet(7, 13)
    assert signal([key, following, SimpleNamespace(bsl=0)], 2) == tmp_path / "signalled.mp4"

    # Compare media time rather than freezing the muxer's choice of timescale.
    output_base = Fraction(*muxer.call_args.args[-2:])
    writes = [c.args for c in muxer.return_value.Mux.call_args_list]
    assert [
        (pts * output_base, dts * output_base, duration * output_base, stream, flag, index)
        for _, pts, dts, duration, stream, flag, index in writes
    ] == [
        (0, 0, Fraction(21, 1000), 0, 1, 0),
        (Fraction(21, 1000), Fraction(21, 1000), Fraction(39, 1000), 0, 0, 1),
    ]
    assert writes[0][0].startswith(b"\x00\x00\x00\x01\x4e\x01")
    assert writes[0][0].endswith(key.bsl_data)
    assert writes[1][0] == following.bsl_data
    muxer.return_value.Finalize.assert_called_once_with()


@pytest.mark.parametrize(
    "failure, message",
    [
        ("dts", "timestamps"),
        ("duration", "timestamps"),
        ("nonkey", "random-access"),
        ("short", "Remuxed 1/2"),
    ],
)
def test_invalid_hdr_track_is_closed(hdr_track, failure, message):
    signal, muxer = hdr_track
    first = packet(0, 7, key=failure != "nonkey")
    if failure == "dts":
        first.dts = 1
    if failure == "duration":
        first.duration = 0
    with pytest.raises(ColorContractError, match=message):
        signal([first], 2 if failure == "short" else 1)
    muxer.return_value.Finalize.assert_called_once_with()


def test_hdr_packet_error_survives_trailer_failure(hdr_track):
    signal, muxer = hdr_track
    muxer.return_value.Mux.return_value = False
    muxer.return_value.Finalize.side_effect = OSError("trailer failed")
    with pytest.raises(MediaPreservationError, match="timestamped NVENC packet") as exc:
        signal([packet(0, 7, key=True)], 1)
    assert any("trailer failed" in note for note in exc.value.__notes__)
    muxer.return_value.Finalize.assert_called_once_with()


def test_hdr_trailer_failure_after_valid_packets_is_not_ignored(hdr_track):
    signal, muxer = hdr_track
    muxer.return_value.Finalize.side_effect = OSError("trailer failed")
    with pytest.raises(OSError, match="trailer failed"):
        signal([packet(0, 7, key=True)], 1)
