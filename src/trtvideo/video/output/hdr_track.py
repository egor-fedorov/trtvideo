"""Rewrite only compressed random-access units; preserve the timed track's clock."""

from ctypes import string_at
from fractions import Fraction
from pathlib import Path

from trtvideo.video.color import ColorContractError
from trtvideo.video.hevc_hdr import StaticHdr, with_static_sei
from trtvideo.video.output.timed_track import TimedVideoTrack


def signal_static_hdr(
    source: Path,
    destination: Path,
    metadata: StaticHdr,
    width: int,
    height: int,
    rate: Fraction,
    expected_frames: int,
) -> Path:
    if metadata == StaticHdr():
        return source
    import PyNvVideoCodec as nvc

    demux = nvc.CreateDemuxer(filename=str(source))
    base = Fraction(demux.GetTimebaseNum(), demux.GetTimebaseDen())
    out = TimedVideoTrack(destination, "hevc", width, height, rate, base)
    count = 0
    try:
        for packet in demux:
            if not packet.bsl:
                continue
            if packet.pts != packet.dts or packet.duration <= 0:
                raise ColorContractError("Cannot preserve timestamps of encoded HDR access unit")
            data = string_at(packet.bsl_data, packet.bsl)
            if packet.key:
                data = with_static_sei(data, metadata)
            elif not count:
                raise ColorContractError("HDR track does not begin with a random-access picture")
            out.write(
                {"data": data, "timestamp": count, "picture_type": 3 if packet.key else 0},
                packet.pts,
                packet.duration,
            )
            count += 1
    finally:
        out.close()
    if count != expected_frames:
        raise ColorContractError(f"Remuxed {count}/{expected_frames} HDR packets")
    return destination
