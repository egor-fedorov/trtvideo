"""NVDEC batch lifetime and frame iteration helpers."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PyNvVideoCodec import DecodedFrame


def iter_locked_decode_frames[FrameT](
    fetch_batch: Callable[[int], Sequence[FrameT]],
    *,
    batch_size: int,
    release_batch: Callable[[], None],
) -> Generator[FrameT, None, None]:
    """Yield frames while keeping each decoder batch locked until GPU work completes."""
    while True:
        frames = fetch_batch(batch_size)
        if not frames:
            return

        try:
            yield from frames
        finally:
            release_batch()


def iter_sequential_frames(
    path: Path, *, gpu_id: int, stream: int, synchronize: Callable[[], None]
) -> Generator[DecodedFrame, None, None]:
    """Read from packet zero without ThreadedDecoder's initial keyframe seek."""
    import PyNvVideoCodec as nvc

    demuxer = nvc.CreateDemuxer(filename=str(path))
    decoder = nvc.CreateDecoder(
        gpuid=gpu_id,
        codec=demuxer.GetNvCodecId(),
        cudastream=stream,
        usedevicememory=True,
        outputColorType=nvc.OutputColorType.NATIVE,
    )
    # An empty packet drains display-order frames delayed by the decoder.
    for packet in chain(demuxer, (nvc.PacketData(),)):
        frames = decoder.Decode(packet)
        if frames:
            try:
                yield from frames
            finally:
                # Decode may reuse the surfaces even if Python still holds a reference.
                synchronize()
