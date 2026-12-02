"""Rewrite only compressed random-access units; preserve the timed track's clock."""

from ctypes import string_at
from fractions import Fraction
from pathlib import Path

from trtvideo.runtime.cleanup import release_after
from trtvideo.video.color import ColorContractError
from trtvideo.video.hevc_hdr import StaticHdr, with_static_sei
from trtvideo.video.nvcodec.encoder import NvencPacket
from trtvideo.video.output.timed_track import TimedVideoTrack


def write_hdr_packet(
    track: TimedVideoTrack, metadata: StaticHdr, packet: NvencPacket, pts: int, duration: int
) -> None:
    if packet["picture_type"] in (2, 3):
        packet = {**packet, "data": with_static_sei(packet["data"], metadata)}
    elif packet["timestamp"] == 0:
        raise ColorContractError("HDR track does not begin with a random-access picture")
    track.write(packet, pts, duration)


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
    with release_after(out.close):
        for packet in demux:
            if not packet.bsl:
                continue
            if packet.pts != packet.dts or packet.duration <= 0:
                raise ColorContractError("Cannot preserve timestamps of encoded HDR access unit")
            write_hdr_packet(
                out,
                metadata,
                {
                    "data": string_at(packet.bsl_data, packet.bsl),
                    "timestamp": count,
                    "picture_type": 3 if packet.key else 0,
                },
                packet.pts,
                packet.duration,
            )
            count += 1
        if count != expected_frames:
            raise ColorContractError(f"Remuxed {count}/{expected_frames} HDR packets")
    return destination
