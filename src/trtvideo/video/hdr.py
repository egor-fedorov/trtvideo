"""Explicit HDR input and model contracts. No native libraries are imported here."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from trtvideo.video.color import ColorContractError, ColorTags
from trtvideo.video.metadata import VideoMetadata

HdrMode = Literal["preserve", "tonemap"]
PQ = "smpte2084"
HLG = "arib-std-b67"
BT709 = ColorTags("tv", "bt709", "bt709", "bt709")


@contextmanager
def release_after(release: Callable[[], object]) -> Generator[None, None, None]:
    """Report cleanup errors without hiding the HDR operation that failed."""
    try:
        yield
    except BaseException as error:
        try:
            release()
        except Exception as cleanup_error:
            error.add_note(f"HDR cleanup also failed: {cleanup_error}")
        raise
    else:
        release()


@dataclass(frozen=True, slots=True)
class HdrContract:
    mode: HdrMode
    source: ColorTags
    chroma: str

    @property
    def domain(self) -> str:
        if self.mode == "tonemap":
            return "sdr"
        return "bt2020-pq" if self.source.color_transfer == PQ else "bt2020-hlg"

    @property
    def output(self) -> ColorTags:
        return self.source if self.mode == "preserve" else BT709


def hdr_contract(
    info: VideoMetadata, mode: HdrMode | None, codec: str, output: Path
) -> HdrContract | None:
    side_data = [str(item.get("side_data_type", "")).lower() for item in info.stream_side_data]
    if any(
        "dovi" in s or "dolby vision" in s or "smpte2094" in s or "hdr10+" in s for s in side_data
    ):
        raise ColorContractError("Dynamic HDR (Dolby Vision/HDR10+) is not supported")
    if info.color_transfer not in (PQ, HLG):
        if mode is not None:
            raise ColorContractError("--hdr-mode requires explicitly signalled PQ or HLG input")
        return None
    if mode is None:
        raise ColorContractError("HDR input requires --hdr-mode preserve or --hdr-mode tonemap")
    if (
        info.codec_name != "hevc"
        or info.profile != "Main 10"
        or info.pix_fmt not in ("p010le", "yuv420p10le")
        or info.bit_depth not in (None, 10)
        or info.field_order not in (None, "unknown", "progressive")
        or info.width % 2
        or info.height % 2
    ):
        raise ColorContractError(
            "HDR requires progressive HEVC Main10 10-bit 4:2:0 with even dimensions; "
            f"got {info.codec_name}/{info.profile}/{info.pix_fmt}, bit_depth={info.bit_depth}, "
            f"field_order={info.field_order}, {info.width}x{info.height}"
        )
    if (
        info.color_space != "bt2020nc"
        or info.color_primaries != "bt2020"
        or info.color_range not in ("pc", "tv")
    ):
        raise ColorContractError(
            "HDR requires explicit BT.2020 primaries, bt2020nc matrix and tv/pc range"
        )
    chroma = info.chroma_location
    if chroma not in ("left", "topleft"):
        raise ColorContractError(
            f"Unsupported HDR chroma_location={chroma!r}; expected left or topleft"
        )
    if mode == "preserve" and (codec != "hevc" or output.suffix.lower() not in (".mp4", ".mkv")):
        raise ColorContractError("--hdr-mode preserve requires HEVC Main10 in MP4 or MKV")
    return HdrContract(
        mode,
        ColorTags(info.color_range, info.color_space, info.color_transfer, info.color_primaries),
        chroma,
    )
