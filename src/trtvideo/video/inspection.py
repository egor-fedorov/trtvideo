"""Shared FFmpeg observations for validating completed media files."""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def is_content_video(stream: Mapping[str, Any]) -> bool:
    """Whether a stream contains video frames rather than attached cover art."""
    return stream.get("codec_type") == "video" and not stream.get("disposition", {}).get(
        "attached_pic"
    )


def counted_streams_command(
    path: Path, *, include_format: bool = False, include_chapters: bool = False
) -> list[str]:
    command = ["ffprobe", "-v", "error", "-count_frames", "-show_streams"]
    if include_format:
        command.append("-show_format")
    if include_chapters:
        command.append("-show_chapters")
    return [*command, "-of", "json", str(path)]


def video_packets_command(
    path: Path, fields: str = "pts,dts,pts_time,dts_time,duration_time,flags"
) -> list[str]:
    return [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "V:0",
        "-show_packets",
        "-show_entries",
        f"packet={fields}",
        "-of",
        "json",
        str(path),
    ]


def full_decode_command(path: Path, *stream_maps: str) -> list[str]:
    command = ["ffmpeg", "-v", "error", "-xerror", "-i", str(path)]
    for stream_map in stream_maps:
        command.extend(("-map", stream_map))
    return [*command, "-f", "null", "-"]


def first_invalid_timestamp(packets: Sequence[Mapping[str, object]], field: str) -> int | None:
    """Find a missing, non-integer or non-increasing tick; callers enforce packet counts."""
    previous: int | None = None
    for index, packet in enumerate(packets):
        raw = packet.get(field) if isinstance(packet, Mapping) else None
        if isinstance(raw, int) and not isinstance(raw, bool):
            tick = raw
        elif isinstance(raw, str) and re.fullmatch(r"[+-]?[0-9]+", raw):
            try:
                tick = int(raw)
            except ValueError:
                return index
        else:
            return index
        if previous is not None and tick <= previous:
            return index
        previous = tick
    return None
