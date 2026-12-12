import hashlib
import io
import json
import struct
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from trtvideo.models.color_domain import require_model_domain
from trtvideo.video.hdr import HLG, PQ, hdr_contract
from trtvideo.video.hevc_hdr import StaticHdr, _record, _sei, with_static_sei
from trtvideo.video.metadata import VideoMetadata
from trtvideo.video.output.hdr_track import write_hdr_packet
from trtvideo.video.sequence import _headers

INFO = VideoMetadata(
    320,
    192,
    24,
    "24/1",
    12,
    pix_fmt="yuv420p10le",
    codec_name="hevc",
    profile="Main 10",
    field_order="progressive",
    chroma_location="left",
    color_range="tv",
    color_space="bt2020nc",
    color_primaries="bt2020",
    color_transfer=PQ,
)


@pytest.mark.parametrize("transfer,domain", [(PQ, "bt2020-pq"), (HLG, "bt2020-hlg")])
def test_modes(transfer, domain):
    info = replace(INFO, color_transfer=transfer)
    preserve = hdr_contract(info, "preserve", "hevc", Path("out.mkv"))
    assert preserve.domain == domain and preserve.output.color_transfer == transfer
    tone = hdr_contract(info, "tonemap", "h264", Path("out.mp4"))
    assert tone.domain == "sdr" and tone.output.color_transfer == "bt709"
    with pytest.raises(ValueError, match="requires --hdr-mode"):
        hdr_contract(info, None, "hevc", Path("out.mp4"))
    with pytest.raises(ValueError, match="Main10"):
        hdr_contract(info, "preserve", "h264", Path("out.mp4"))


@pytest.mark.parametrize(
    "overrides",
    [
        {"bit_depth": 12},
        {"profile": "Main"},
        {"field_order": "tt"},
        {"pix_fmt": "yuv420p"},
        {"color_range": None},
        {"color_space": "bt709"},
        {"color_transfer": "bt709"},
        {"color_transfer": "unknown"},
        {"color_transfer": None},
        {"stream_side_data": ({"side_data_type": "DOVI configuration record"},)},
    ],
)
def test_unsupported(overrides):
    with pytest.raises(ValueError):
        hdr_contract(replace(INFO, **overrides), "preserve", "hevc", Path("out.mp4"))


def test_domain_requires_matching_engine(tmp_path):
    engine = tmp_path / "test.engine"
    engine.write_bytes(b"engine")
    assert require_model_domain(engine, "sdr") is None
    with pytest.raises(ValueError, match="not bt2020-pq"):
        require_model_domain(engine, "bt2020-pq")
    Path(f"{engine}.json").write_text(
        json.dumps(
            {
                "engine_sha256": hashlib.sha256(b"engine").hexdigest(),
                "model_color_domains": ["bt2020-pq"],
            }
        )
    )
    assert require_model_domain(engine, "bt2020-pq") == hashlib.sha256(b"engine").hexdigest()
    with pytest.raises(ValueError, match="not sdr"):
        require_model_domain(engine, "sdr")
    Path(f"{engine}.json").write_text(json.dumps({"model_color_domains": ["bt2020-pq"]}))
    with pytest.raises(ValueError, match="SHA-256"):
        require_model_domain(engine, "bt2020-pq")


def test_sei_roundtrip_and_access_unit_order():
    master = struct.pack(">8H2I", 8500, 39850, 6550, 2300, 35400, 14600, 15635, 16450, 10000000, 1)
    meta = StaticHdr(master, (1000, 300))
    vps = b"\x00\x00\x01\x40\x01\x80"
    idr = b"\x00\x00\x01\x26\x01\x80"
    nals = list(_headers(io.BytesIO(with_static_sei(vps + idr, meta))))
    assert [n[0] >> 1 for n in nals] == [32, 39, 19]
    records = dict(_sei(nals[1]))
    assert records == {137: master, 144: struct.pack(">HH", 1000, 300)}
    with pytest.raises(ValueError, match="changing"):
        _record(records, 144, b"\0" * 4)
    assert meta.source_peak(hlg=False) == 1000


def test_annex_b_padding_and_empty_units_do_not_hide_static_metadata():
    short = b"\x00\x00\x01"
    long = b"\x00" + short
    sps = b"\x42\x01\x80"
    light = struct.pack(">HH", 1000, 300)
    sei = b"\x4e\x01\x90\x04" + light + b"\x80"
    stream = b"\x00" + long + sps + short + long + sei + long + b"\x00" * 5
    assert list(_headers(io.BytesIO(stream))) == [sps, sei]
    assert dict(_sei(sei)) == {144: light}
    assert list(_headers(io.BytesIO(b"\x00" * 5))) == []


@pytest.mark.parametrize("prefix_bytes", [1, 2, 3])
def test_annex_b_start_code_across_read_boundary(prefix_bytes):
    start = b"\x00\x00\x00\x01"
    first = b"\x42\x01" + b"\x80" * (65536 - len(start) - 2 - prefix_bytes)
    last = b"\x50\x01\x80"
    stream = start + first + start + last + b"\x00" * 3
    assert list(_headers(io.BytesIO(stream))) == [first, last]


def test_source_peak_precedence():
    mastering = struct.pack(">8H2I", *([0] * 8), 40000000, 1)
    assert StaticHdr(mastering, (650, 20)).source_peak(hlg=False) == 650
    assert StaticHdr(mastering, (0, 0)).source_peak(hlg=False) == 4000
    assert StaticHdr().source_peak(hlg=False) == 1000
    assert StaticHdr(mastering, (650, 20)).source_peak(hlg=True) == 1000


def test_static_hdr_packet_writer_preserves_clock_and_requires_key_start():
    track = Mock()
    metadata = StaticHdr(light=(1000, 300))
    data = b"\x00\x00\x01\x26\x01\x80"
    packet = {"data": data, "timestamp": 0, "picture_type": 0}
    with pytest.raises(ValueError, match="random-access"):
        write_hdr_packet(track, metadata, packet, 12, 3)
    track.write.assert_not_called()
    for kind in (2, 3):
        key = {**packet, "picture_type": kind}
        write_hdr_packet(track, metadata, key, 12, 3)
        track.write.assert_called_with({**key, "data": with_static_sei(data, metadata)}, 12, 3)
        assert key["data"] == data
    other = {**packet, "timestamp": 1}
    write_hdr_packet(track, metadata, other, 15, 2)
    track.write.assert_called_with(other, 15, 2)
