"""FFprobe adapter for normalized video metadata."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from trtvideo.video.geometry import DisplayGeometry
from trtvideo.video.inspection import is_content_video
from trtvideo.video.metadata import VideoMetadata, VideoTrackProperties


class VideoProbeError(RuntimeError):
    """Raised when FFprobe cannot produce valid primary-stream metadata."""


_MP4_FORMAT_TAGS = {"major_brand", "minor_version", "compatible_brands", "encoder"}
_MP4_VIDEO_TAGS = {"language", "handler_name", "vendor_id", "encoder"}


def _plain_h264_track(info: VideoMetadata, stream: dict[str, Any]) -> bool:
    disposition = stream.get("disposition")
    return (
        info.codec_name == "h264"
        and info.pix_fmt == "yuv420p"
        and info.geometry == DisplayGeometry()
        and not info.stream_side_data
        and stream.get("tags", {}).keys() <= _MP4_VIDEO_TAGS
        and isinstance(disposition, dict)
        and disposition.get("attached_pic") == 0
        and not any(value for key, value in disposition.items() if key != "default")
    )


def _parse_optional_int(value: Any) -> int | None:
    if value in {None, "", "N/A"}:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _nominal_rate(stream: dict[str, Any]) -> Fraction:
    # r_frame_rate can describe the timestamp grid rather than the VFR cadence.
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            rate = Fraction(str(stream.get(key)))
        except (ValueError, ZeroDivisionError):
            continue
        if 0 < rate.numerator < 2**31 and rate.denominator < 2**31:
            return rate
    raise VideoProbeError("No valid video frame rate for encoder rate control")


def _video_metadata(stream: dict[str, Any], container_bit_rate: int | None) -> VideoMetadata:
    rate = _nominal_rate(stream)
    try:
        return VideoMetadata(
            width=int(stream["width"]),
            height=int(stream["height"]),
            fps=float(rate),
            fps_str=f"{rate.numerator}/{rate.denominator}",
            nb_frames=_parse_optional_int(stream.get("nb_frames")) or 0,
            time_base=Fraction(stream["time_base"]) if stream.get("time_base") else None,
            start_pts=int(stream["start_pts"])
            if stream.get("start_pts") not in (None, "N/A")
            else None,
            duration_ts=_parse_optional_int(stream.get("duration_ts")),
            pix_fmt=stream.get("pix_fmt"),
            codec_name=stream.get("codec_name"),
            profile=stream.get("profile"),
            bit_depth=_parse_optional_int(stream.get("bits_per_raw_sample")),
            chroma_location=stream.get("chroma_location"),
            field_order=stream.get("field_order"),
            stream_side_data=tuple(stream.get("side_data_list") or ()),
            color_range=stream.get("color_range"),
            color_space=stream.get("color_space"),
            color_transfer=stream.get("color_transfer"),
            color_primaries=stream.get("color_primaries"),
            video_bit_rate=_parse_optional_int(stream.get("bit_rate")),
            container_bit_rate=container_bit_rate,
            geometry=DisplayGeometry.from_stream(stream),
            track_properties=VideoTrackProperties.from_stream(stream),
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise VideoProbeError(f"FFprobe returned invalid video metadata: {exc}") from exc


def probe_video(input_path: str | Path) -> VideoMetadata:
    """Read the single content video stream; the decoder cannot select a track by index."""
    command = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_entries",
        "stream:format:chapter=id",
        str(input_path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except OSError as exc:
        raise VideoProbeError(f"Cannot run ffprobe: {exc}") from exc
    if result.returncode != 0:
        details = result.stderr.strip() or "ffprobe returned no error details"
        raise VideoProbeError(f"FFprobe failed: {details}")

    try:
        payload: Any = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise VideoProbeError(f"FFprobe returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise VideoProbeError("FFprobe output must be a JSON object")

    format_payload = payload.get("format", {})
    if not isinstance(format_payload, dict):
        raise VideoProbeError("FFprobe format metadata must be a JSON object")
    container_bit_rate = _parse_optional_int(format_payload.get("bit_rate"))

    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise VideoProbeError("FFprobe output does not contain a stream list")
    videos = [s for s in streams if isinstance(s, dict) and is_content_video(s)]
    if not videos:
        raise VideoProbeError("No video stream found (attached pictures are not processed)")
    if len(videos) != 1:
        raise VideoProbeError(
            f"Found {len(videos)} video streams; remux the input with exactly one video track"
        )
    stream = videos[0]
    info = _video_metadata(stream, container_bit_rate)
    format_tags = format_payload.get("tags", {})
    if (
        Path(input_path).suffix.lower() == ".mp4"
        and "mp4" in str(format_payload.get("format_name", "")).split(",")
        and len(streams) == 1
        and payload.get("chapters") == []
        and isinstance(format_tags, dict)
        and format_tags.keys() <= _MP4_FORMAT_TAGS
        and _plain_h264_track(info, stream)
    ):
        return replace(info, mp4_copy_candidate=True)
    return info


def _packet_times(path: Path, interval: str) -> list[dict[str, Any]]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-read_intervals",
            interval,
            "-show_packets",
            "-show_entries",
            "packet=pts,duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise VideoProbeError(f"Cannot probe video packet timestamps: {result.stderr.strip()}")
    return json.loads(result.stdout).get("packets", [])


def validate_video_clock(path: Path, info: VideoMetadata) -> None:
    if info.time_base is None or info.time_base <= 0:
        raise VideoProbeError("Input video has no valid presentation time base")
    if info.start_pts is None and not any(
        isinstance(packet.get("pts"), int) for packet in _packet_times(path, "%+#16")
    ):
        raise VideoProbeError(
            "Input video has no presentation timestamps; use a timestamped container"
        )


def last_frame_end(path: Path, info: VideoMetadata, pts: int) -> int:
    """Get the end of the video stream, not the (possibly longer) audio track."""
    if info.start_pts is not None and info.duration_ts is not None:
        end = info.start_pts + info.duration_ts
        if end > pts:
            return end
    # Matroska commonly has no stream duration. Seek to the last displayed
    # frame's GOP and match its packet by PTS, not by decode order.
    assert info.time_base is not None
    for packet in _packet_times(path, f"{float(pts * info.time_base):.6f}%"):
        if str(packet.get("pts")) == str(pts):
            duration = _parse_optional_int(packet.get("duration"))
            if duration is not None:
                return pts + duration
    raise VideoProbeError(f"Cannot determine the duration of the last video frame at PTS {pts}")
