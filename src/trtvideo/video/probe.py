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
from trtvideo.video.metadata import ContainerMetadata, VideoMetadata, VideoTrackProperties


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


def _container_metadata(streams: list[dict[str, Any]], tags: dict[str, str]) -> ContainerMetadata:
    try:
        subtitles = tuple(
            (int(s["index"]), Fraction(s["time_base"]))
            for s in streams
            if s.get("codec_type") == "subtitle"
        )
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        raise VideoProbeError("Invalid subtitle time base") from exc
    audio_scales: set[int] = set()
    for stream in streams:
        if stream.get("codec_type") != "audio":
            continue
        if sample_rate := _parse_optional_int(stream.get("sample_rate")):
            audio_scales.add(sample_rate)
        try:
            base = Fraction(str(stream.get("time_base")))
        except (ValueError, ZeroDivisionError):
            continue
        if base > 0:
            audio_scales.add(base.denominator)
    normalized = {name.lower(): value for name, value in tags.items()}
    return ContainerMetadata(
        subtitle_clocks=subtitles,
        audio_timescales=tuple(sorted(audio_scales)),
        title=normalized.get("title") or None,
        comment=normalized.get("comment") or None,
    )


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
    if not isinstance(streams, list) or not all(isinstance(s, dict) for s in streams):
        raise VideoProbeError("FFprobe output does not contain a stream list")
    videos = [s for s in streams if is_content_video(s)]
    if not videos:
        raise VideoProbeError("No video stream found (attached pictures are not processed)")
    if len(videos) != 1:
        raise VideoProbeError(
            f"Found {len(videos)} video streams; remux the input with exactly one video track"
        )
    stream = videos[0]
    format_tags = format_payload.get("tags", {})
    if not isinstance(format_tags, dict):
        raise VideoProbeError("FFprobe format tags must be a JSON object")
    info = replace(
        _video_metadata(stream, container_bit_rate),
        container=_container_metadata(streams, format_tags),
    )
    formats = str(format_payload.get("format_name", "")).split(",")
    if "matroska" in formats or "webm" in formats:
        # FFprobe may infer this field from a longer audio track. Use video packets at EOF.
        return replace(info, duration_ts=None)
    if (
        Path(input_path).suffix.lower() == ".mp4"
        and "mp4" in formats
        and len(streams) == 1
        and payload.get("chapters") == []
        and format_tags.keys() <= _MP4_FORMAT_TAGS
        and _plain_h264_track(info, stream)
    ):
        return replace(info, mp4_copy_candidate=True)
    return info


def _probe_timing(
    path: Path, section: str, *options: str, selector: str = "V:0"
) -> list[dict[str, Any]]:
    kind = "subtitle" if selector == "s" else "video"
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                selector,
                *options,
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
        )
        # A partial MP4 can produce both valid JSON and demuxer errors with exit code zero.
        if result.returncode or result.stderr.strip():
            raise VideoProbeError(f"Cannot verify {kind} packets: {result.stderr.strip()}")
        payload = json.loads(result.stdout)
    except (OSError, ValueError) as exc:
        raise VideoProbeError(f"Cannot verify {kind} packets: {exc}") from exc
    rows = payload.get(section) if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise VideoProbeError("Invalid FFprobe timing data")
    return rows


def last_subtitle_end(path: Path, container: ContainerMetadata) -> Fraction | None:
    """Check all copied cues: a long overlapping cue need not be the last packet."""
    clocks = dict(container.subtitle_clocks)
    packets = _probe_timing(
        path, "packets", "-show_entries", "packet=stream_index,pts,duration", selector="s"
    )
    latest = None
    for packet in packets:
        index = packet.get("stream_index")
        base = clocks.get(index) if isinstance(index, int) else None
        pts, duration = packet.get("pts"), packet.get("duration")
        if (
            base is None
            or base <= 0
            or not isinstance(pts, int)
            or not isinstance(duration, int)
            or duration <= 0
        ):
            raise VideoProbeError(
                "Cannot verify subtitle packet timing for --max-frames; "
                "trim subtitles first or process the full video"
            )
        end = (pts + duration) * base
        if latest is None or end > latest:
            latest = end
    return latest


def _packet_times(path: Path, interval: str) -> dict[int, int | None]:
    packets = _probe_timing(
        path, "packets", "-read_intervals", interval, "-show_entries", "packet=pts,duration,flags"
    )
    times = {}
    for packet in packets:
        flags = packet.get("flags", "")
        if "C" in flags:
            raise VideoProbeError("Corrupt video packet")
        pts = packet.get("pts")
        if "D" not in flags and isinstance(pts, int):
            times[pts] = _parse_optional_int(packet.get("duration"))
    return times


def _first_packet_pts(path: Path) -> int:
    packets = _packet_times(path, "%+#16")
    if not packets:
        raise VideoProbeError(
            "Input video has no presentation timestamps; use a timestamped container"
        )
    return min(packets)


def validate_video_clock(path: Path, info: VideoMetadata) -> None:
    if info.time_base is None or info.time_base <= 0:
        raise VideoProbeError("Input video has no valid presentation time base")
    if info.start_pts is None:
        _first_packet_pts(path)


def validate_decoded_start(path: Path, info: VideoMetadata, pts: int) -> None:
    """Some MKV seeks silently start the decoder at the second keyframe."""
    if info.start_pts != pts:
        first = _first_packet_pts(path)
        if first != pts:
            raise VideoProbeError(f"Decoder started at PTS {pts}, expected first video PTS {first}")


def last_frame_end(
    path: Path, info: VideoMetadata, pts: int, *, decoded_frames: int | None = None
) -> int:
    """Get the end of the video stream, not the (possibly longer) audio track."""
    end = None
    if info.start_pts is not None and info.duration_ts is not None:
        end = info.start_pts + info.duration_ts
        if end > pts and info.nb_frames and info.nb_frames == decoded_frames:
            return end

    # Read the last GOP by presentation timestamp, not packet decode order.
    assert info.time_base is not None
    packets = _packet_times(path, f"{float(pts * info.time_base):.6f}%")
    if not packets or max(packets) != pts:
        raise VideoProbeError(f"Decoded EOF at PTS {pts} does not match the final video packet")
    duration = packets[pts]
    if duration is None:
        raise VideoProbeError(f"Cannot determine the duration of the last video frame at PTS {pts}")
    packet_end = pts + duration
    if decoded_frames is not None and info.nb_frames and info.nb_frames != decoded_frames:
        if end is not None and packet_end != end:
            raise VideoProbeError(
                f"Incomplete video: decoded {decoded_frames} frames ending at {packet_end}, "
                f"header declares {info.nb_frames} frames ending at {end}"
            )
        # Only a suspect frame count needs a whole-file packet count (no decoding).
        video = _probe_timing(
            path, "streams", "-count_packets", "-show_entries", "stream=nb_read_packets"
        )
        if (
            len(video) != 1
            or _parse_optional_int(video[0].get("nb_read_packets")) != decoded_frames
        ):
            raise VideoProbeError("Decoded frame count does not match the source video packets")
    return packet_end
