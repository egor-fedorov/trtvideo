"""Frame-rate parsing helpers."""

from collections.abc import Mapping
from fractions import Fraction


def parse_stream_fps(stream: Mapping[str, object]) -> Fraction | None:
    """Return the first usable nominal FFprobe rate, or None if both are unknown."""
    # r_frame_rate can describe the timestamp grid rather than the VFR cadence.
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            rate = Fraction(str(stream.get(key)))
        except (ValueError, ZeroDivisionError):
            continue
        if 0 < rate.numerator < 2**31 and rate.denominator < 2**31:
            return rate
    return None


def parse_fps_fraction(value: str) -> Fraction:
    """Parse ffprobe-style frame rate strings such as ``30000/1001``."""
    if "/" in value:
        numerator, denominator = map(int, value.split("/", 1))
        if denominator == 0:
            return Fraction(0, 1)
        return Fraction(numerator, denominator)
    return Fraction(value)


def parse_fps(value: str) -> float:
    """Parse a frame-rate string into a float for reporting and arithmetic."""
    return float(parse_fps_fraction(value))
