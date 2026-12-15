"""NVENC target-bitrate estimation."""

AUTO_BITRATE_COMPLEXITY_EXPONENT = 0.6
# NVENC's VBV buffer size is an unsigned 32-bit count of bits.
VBV_SECONDS = 2
MAX_NVENC_BITRATE_BPS = (2**32 - 1) // VBV_SECONDS


def auto_bitrate_from_source(
    *,
    source_bitrate: int,
    input_w: int,
    input_h: int,
    output_w: int,
    output_h: int,
    input_fps: float,
    output_fps: float,
) -> tuple[int, float, float]:
    """Estimate target bitrate from source bitrate and output complexity."""
    input_pixels = input_w * input_h
    output_pixels = output_w * output_h
    pixel_ratio = output_pixels / input_pixels if input_pixels > 0 else 1.0
    fps_ratio = output_fps / input_fps if input_fps > 0 and output_fps > 0 else 1.0
    scale = (pixel_ratio * fps_ratio) ** AUTO_BITRATE_COMPLEXITY_EXPONENT
    return int(source_bitrate * scale), pixel_ratio, fps_ratio
