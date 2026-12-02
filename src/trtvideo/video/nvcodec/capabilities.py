"""Device-specific codec prerequisites shared by HDR processing and doctor."""

from trtvideo.video.color import ColorContractError


def require_main10_decoder(device: int, size: tuple[int, int] | None = None) -> None:
    import PyNvVideoCodec as nvc

    try:
        caps = nvc.GetDecoderCaps(gpuid=device, codec=nvc.cudaVideoCodec.HEVC, bitdepth=10)
    except RuntimeError as exc:
        raise ColorContractError(f"Cannot query HEVC Main10 NVDEC on GPU {device}: {exc}") from exc
    if not caps.get("supported"):
        raise ColorContractError(f"GPU {device} cannot decode HEVC Main10")
    if size is not None:
        width, height = size
        if not (
            caps["width_min"] <= width <= caps["width_max"]
            and caps["height_min"] <= height <= caps["height_max"]
        ):
            raise ColorContractError(f"GPU {device} cannot decode HEVC Main10 at {width}x{height}")


def require_encoder(device: int, codec: str, *, ten_bit: bool) -> None:
    import PyNvVideoCodec as nvc

    try:
        caps = nvc.GetEncoderCaps(gpuid=device, codec=codec)
    except RuntimeError as exc:
        raise ColorContractError(f"Cannot query {codec} NVENC on GPU {device}: {exc}") from exc
    if not caps or (ten_bit and not caps.get("support_10bit_encode")):
        raise ColorContractError(f"GPU {device} lacks the required {codec} NVENC profile")
