"""SDR color contract shared by the production video path."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from trtvideo.video.metadata import VideoMetadata

_UNKNOWN_VALUES = {None, "", "unknown", "unspecified"}
_HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}


# Keep CV-CUDA conversion and H.273 bitstream signalling in lockstep.
_MATRICES = {
    "bt709": ("bt709", 1),
    "bt470bg": ("bt601", 5),
    "smpte170m": ("bt601", 6),
    "bt2020nc": ("bt2020", 9),
}
_PRIMARIES = {
    "bt709": 1,
    "bt470m": 4,
    "bt470bg": 5,
    "smpte170m": 6,
    "smpte240m": 7,
    "film": 8,
    "bt2020": 9,
    "smpte428": 10,
    "smpte431": 11,
    "smpte432": 12,
    "ebu3213": 22,
    "jedec-p22": 22,
}
_TRANSFERS = {
    "smpte2084": 16,
    "arib-std-b67": 18,
    "bt709": 1,
    "gamma22": 4,
    "gamma28": 5,
    "smpte170m": 6,
    "smpte240m": 7,
    "linear": 8,
    "log": 9,
    "log_sqrt": 10,
    "iec61966-2-4": 11,
    "bt1361e": 12,
    "iec61966-2-1": 13,
    "bt2020-10": 14,
    "bt2020-12": 15,
    "smpte428": 17,
}


class ColorContractError(ValueError):
    """Raised when input color metadata is outside the supported contract."""


def _value_or_default(value: str | None, default: str) -> str:
    return value if value not in _UNKNOWN_VALUES and value is not None else default


@dataclass(frozen=True, slots=True)
class ColorTags:
    """Color signals shared by the elementary stream and the container."""

    color_range: str
    color_space: str
    color_transfer: str
    color_primaries: str

    @property
    def limited_range(self) -> bool:
        return self.color_range != "pc"

    @property
    def cvcuda_spec_name(self) -> str:
        return _MATRICES[self.color_space][0]

    def verify_sdr_output(self, info: VideoMetadata, codec: str) -> None:
        """Check the final mux without applying the defaults allowed on input."""
        formats = ("yuv420p",) if self.limited_range else ("yuv420p", "yuvj420p")
        # FFmpeg uses both names for H.273 primaries code 22.
        primaries = tuple(
            name for name, code in _PRIMARIES.items() if code == _PRIMARIES[self.color_primaries]
        )
        for field, actual, expected in (
            ("codec_name", info.codec_name, (codec,)),
            ("pix_fmt", info.pix_fmt, formats),
            ("color_range", info.color_range, (self.color_range,)),
            ("color_space", info.color_space, (self.color_space,)),
            ("color_transfer", info.color_transfer, (self.color_transfer,)),
            ("color_primaries", info.color_primaries, primaries),
        ):
            if actual not in expected:
                level = "limited" if self.limited_range else "full"
                raise ColorContractError(
                    f"Final mux reported {field}={actual!r}, expected {' or '.join(expected)} "
                    f"for {level}-range 8-bit SDR"
                )

    def ffmpeg_args(self) -> list[str]:
        """Return explicit FFmpeg output color tags."""
        return [
            "-color_range",
            self.color_range,
            "-colorspace",
            self.color_space,
            "-color_trc",
            self.color_transfer,
            "-color_primaries",
            self.color_primaries,
        ]

    def bitstream_args(self, codec: str, *, sar: Fraction = Fraction(1)) -> list[str]:
        """Set VUI as well as container tags: HEVC readers may prefer the SPS."""
        values = (
            f"colour_primaries={_PRIMARIES[self.color_primaries]}:"
            f"transfer_characteristics={_TRANSFERS[self.color_transfer]}:"
            f"matrix_coefficients={_MATRICES[self.color_space][1]}:"
            f"video_full_range_flag={int(not self.limited_range)}"
        )
        if sar != 1:
            values += f":sample_aspect_ratio={sar.numerator}/{sar.denominator}"
        return ["-bsf:v", f"{codec}_metadata={values}"]

    def remux_args(self, codec: str, *, sar: Fraction, chroma: str) -> list[str]:
        # A Matroska tag can override the position in the elementary stream.
        location = {"left": 0, "center": 1, "topleft": 2}[chroma]
        bitstream = self.bitstream_args(codec, sar=sar)
        bitstream[-1] += f":chroma_sample_loc_type={location}"
        return [*self.ffmpeg_args(), "-chroma_sample_location:v:0", chroma, *bitstream]


@dataclass(frozen=True, slots=True)
class SdrColorContract(ColorTags):
    def __post_init__(self) -> None:
        if self.color_transfer in _HDR_TRANSFERS:
            raise ColorContractError(
                f"HDR input is not supported: color_transfer={self.color_transfer}. "
                "Convert/tonemap to SDR first."
            )
        for field, value, supported in (
            ("color_space", self.color_space, tuple(_MATRICES)),
            ("color_range", self.color_range, ("pc", "tv")),
            ("color_transfer", self.color_transfer, tuple(_TRANSFERS)),
            ("color_primaries", self.color_primaries, tuple(_PRIMARIES)),
        ):
            if value not in supported:
                raise ColorContractError(
                    f"Unsupported SDR {field}={value!r}. Convert explicitly to SDR BT.709 first."
                )

    @classmethod
    def from_video_info(cls, info: VideoMetadata) -> SdrColorContract:
        if info.chroma_location not in _UNKNOWN_VALUES and info.chroma_location not in (
            "left",
            "center",
        ):
            raise ColorContractError(
                f"Unsupported SDR chroma_location={info.chroma_location!r}; "
                "resample to left or center chroma before processing."
            )
        default_space = "bt709" if info.width >= 1280 or info.height >= 720 else "smpte170m"
        color_range = _value_or_default(
            info.color_range, "pc" if info.pix_fmt == "yuvj420p" else "tv"
        )
        if info.pix_fmt == "yuvj420p" and color_range != "pc":
            raise ColorContractError(
                f"Full-range yuvj420p conflicts with color_range={color_range!r}"
            )
        return cls(
            color_range=color_range,
            color_space=_value_or_default(info.color_space, default_space),
            color_transfer=_value_or_default(info.color_transfer, default_space),
            color_primaries=_value_or_default(info.color_primaries, default_space),
        )
