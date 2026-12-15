"""FFmpeg-based validation for benchmark video outputs."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any

from benchmarks.scripts.contracts.benchmark import BITRATE_TOLERANCE, INCOMPLETE_MP4
from benchmarks.scripts.contracts.repeatability import valid_fingerprints
from trtvideo.video.inspection import (
    first_invalid_timestamp,
    video_packets_command,
)


class OutputValidationError(RuntimeError):
    """Raised when FFmpeg cannot inspect a benchmark output."""


class _UnfinalizedMP4(OutputValidationError):
    """The muxer did not finish writing an MP4 header."""


@dataclass(frozen=True)
class OutputContract:
    """Expected media properties for one benchmark output."""

    width: int
    height: int
    fps: str
    frames: int
    codec: str = "h264"
    pixel_format: str = "yuv420p"
    color_range: str = "tv"
    color_space: str = "bt709"
    color_transfer: str = "bt709"
    color_primaries: str = "bt709"
    has_b_frames: int | None = 0
    gop_frames: int | None = None
    target_bitrate_mbps: float | None = None
    bitrate_tolerance: float = BITRATE_TOLERANCE
    require_monotonic_pts: bool = True
    require_monotonic_dts: bool = True


def _run_json_command(command: list[str]) -> dict[str, Any]:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        message = f"Command failed: {' '.join(command)}: {detail}"
        lines = detail.splitlines()
        if (
            command[-1].endswith(".mp4")
            and len(lines) == 2
            and lines[0].startswith("[mov,")
            and lines[0].endswith("] moov atom not found")
            and lines[1] == f"{command[-1]}: Invalid data found when processing input"
        ):
            # A corrupt non-video file named *.mp4 can produce the same stderr.
            try:
                with Path(command[-1]).open("rb") as source:
                    if source.read(8)[4:] == b"ftyp":
                        raise _UnfinalizedMP4(message)
            except OSError as exc:
                raise OutputValidationError(f"{message}; cannot read header: {exc}") from exc
        raise OutputValidationError(message)
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise OutputValidationError(f"Invalid JSON from {' '.join(command)}: {exc}") from exc
    if not isinstance(value, dict):
        raise OutputValidationError(f"Expected JSON object from {' '.join(command)}")
    return value


def _final_frame_count(progress: str) -> int | None:
    """Only trust the frame count in FFmpeg's completed progress record."""
    count = None
    for line in progress.splitlines():
        key, _, value = line.partition("=")
        if key == "frame":
            count = int(value) if value.isascii() and value.isdecimal() else None
        elif key == "progress":
            if value == "end":
                return count
            count = None
    return None


def probe_output(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str | None]:
    """Decode and inspect an output without including validation in timed work."""
    # Map exactly one video and preserve its cadence: no generated or dropped frames.
    decode_args = [
        "-v",
        "error",
        "-xerror",
        "-nostats",
        "-threads:v",
        "1",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-vf",
        "extractplanes=y",
        "-threads:v",
        "1",
        "-f",
        "framehash",
        "-hash",
        "murmur3",
        "pipe:1",
    ]
    # Separate progress from framehash records and decoder errors. Never send
    # raw pixels through Python or start a second decode for repeatability.
    with TemporaryFile(mode="w+") as progress:
        fd = progress.fileno()
        decode = subprocess.run(
            ["ffmpeg", "-progress", f"pipe:{fd}", *decode_args],
            pass_fds=(fd,),
            capture_output=True,
            text=True,
            check=False,
        )
        progress.seek(0)
        count = _final_frame_count(progress.read())
    decode_error = decode.stderr.strip() or None
    if decode.returncode != 0 and decode_error is None:
        decode_error = f"ffmpeg decode exited with code {decode.returncode}"

    if count is None and decode_error is None:
        decode_error = "ffmpeg decode did not report a final frame count"
    fingerprints = [
        line.rsplit(",", 1)[-1].strip()
        for line in decode.stdout.splitlines()
        if line and not line.startswith("#")
    ]
    if decode_error is None and count is not None and not valid_fingerprints(fingerprints, count):
        decode_error = "ffmpeg decode did not report one luma fingerprint per frame"
    probe = _run_json_command(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    )
    probe["decoded_video_frames"] = count if decode_error is None else None
    probe["luma_murmur3"] = fingerprints
    packet_probe = _run_json_command(video_packets_command(path))
    packets = packet_probe.get("packets", [])
    if not isinstance(packets, list):
        raise OutputValidationError("ffprobe packets field is not a list")
    return probe, packets, decode_error


def _parse_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _check_equal(
    checks: dict[str, bool],
    errors: list[str],
    name: str,
    actual: Any,
    expected: Any,
) -> None:
    passed = actual == expected
    checks[name] = passed
    if not passed:
        errors.append(f"{name}: expected {expected!r}, got {actual!r}")


def validate_output_probe(
    probe: dict[str, Any],
    packets: list[dict[str, Any]],
    *,
    contract: OutputContract,
    decode_error: str | None = None,
) -> dict[str, Any]:
    """Validate parsed FFmpeg metadata against a benchmark output contract."""
    errors: list[str] = []
    checks: dict[str, bool] = {}
    streams = probe.get("streams", [])
    if not isinstance(streams, list):
        streams = []
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    other_streams = [stream for stream in streams if stream.get("codec_type") != "video"]

    checks["full_decode"] = decode_error is None
    if decode_error is not None:
        errors.append(f"full_decode: {decode_error}")
    _check_equal(checks, errors, "video_stream_count", len(video_streams), 1)
    _check_equal(checks, errors, "other_stream_count", len(other_streams), 0)

    stream = video_streams[0] if len(video_streams) == 1 else {}
    _check_equal(checks, errors, "codec", stream.get("codec_name"), contract.codec)
    _check_equal(checks, errors, "width", _parse_int(stream.get("width")), contract.width)
    _check_equal(checks, errors, "height", _parse_int(stream.get("height")), contract.height)
    _check_equal(checks, errors, "pixel_format", stream.get("pix_fmt"), contract.pixel_format)
    _check_equal(checks, errors, "color_range", stream.get("color_range"), contract.color_range)
    _check_equal(checks, errors, "color_space", stream.get("color_space"), contract.color_space)
    _check_equal(
        checks,
        errors,
        "color_transfer",
        stream.get("color_transfer"),
        contract.color_transfer,
    )
    _check_equal(
        checks,
        errors,
        "color_primaries",
        stream.get("color_primaries"),
        contract.color_primaries,
    )
    if contract.has_b_frames is not None:
        _check_equal(
            checks,
            errors,
            "has_b_frames",
            _parse_int(stream.get("has_b_frames")),
            contract.has_b_frames,
        )

    actual_fps = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    try:
        fps_matches = Fraction(str(actual_fps)) == Fraction(contract.fps)
    except (ValueError, ZeroDivisionError):
        fps_matches = False
    checks["fps"] = fps_matches
    if not fps_matches:
        errors.append(f"fps: expected {contract.fps!r}, got {actual_fps!r}")

    frame_count = probe.get("decoded_video_frames")
    _check_equal(checks, errors, "frame_count", frame_count, contract.frames)
    _check_equal(checks, errors, "packet_count", len(packets), contract.frames)

    duration = _parse_float(stream.get("duration"))
    if duration is None:
        duration = _parse_float(probe.get("format", {}).get("duration"))
    expected_duration = contract.frames / float(Fraction(contract.fps))
    duration_tolerance = 1.0 / float(Fraction(contract.fps)) + 1e-6
    duration_matches = (
        duration is not None and abs(duration - expected_duration) <= duration_tolerance
    )
    checks["duration"] = duration_matches
    if not duration_matches:
        errors.append(
            f"duration: expected {expected_duration:.6f}s +/- {duration_tolerance:.6f}s, "
            f"got {duration!r}"
        )

    bad_pts_index = first_invalid_timestamp(packets, "pts")
    bad_dts_index = first_invalid_timestamp(packets, "dts")
    if contract.require_monotonic_pts:
        checks["pts_monotonic"] = bad_pts_index is None
        if bad_pts_index is not None:
            errors.append(f"pts_monotonic: invalid packet at index {bad_pts_index}")
    if contract.require_monotonic_dts:
        checks["dts_monotonic"] = bad_dts_index is None
        if bad_dts_index is not None:
            errors.append(f"dts_monotonic: invalid packet at index {bad_dts_index}")

    keyframe_indices = [
        index for index, packet in enumerate(packets) if "K" in str(packet.get("flags", ""))
    ]
    first_keyframe = bool(keyframe_indices) and keyframe_indices[0] == 0
    checks["first_packet_keyframe"] = first_keyframe
    if not first_keyframe:
        errors.append("first_packet_keyframe: packet 0 is not a keyframe")

    keyframe_gaps = [
        current - previous
        for previous, current in zip(keyframe_indices, keyframe_indices[1:], strict=False)
    ]
    if contract.gop_frames is not None:
        expected_keyframes = max(1, math.ceil(contract.frames / contract.gop_frames))
        gop_matches = len(keyframe_indices) >= expected_keyframes and (
            expected_keyframes == 1
            or (
                bool(keyframe_gaps)
                and all(abs(gap - contract.gop_frames) <= 1 for gap in keyframe_gaps)
            )
        )
        checks["keyframe_interval"] = gop_matches
        if not gop_matches:
            errors.append(
                f"keyframe_interval: expected {contract.gop_frames} +/- 1 frames, "
                f"got {keyframe_gaps!r}"
            )

    stream_bitrate = _parse_int(stream.get("bit_rate"))
    container_bitrate = _parse_int(probe.get("format", {}).get("bit_rate"))
    actual_bitrate = stream_bitrate or container_bitrate
    bitrate_delta: float | None = None
    if contract.target_bitrate_mbps is not None:
        target_bitrate = contract.target_bitrate_mbps * 1_000_000
        if actual_bitrate is not None:
            bitrate_delta = abs(actual_bitrate - target_bitrate) / target_bitrate
        bitrate_matches = bitrate_delta is not None and bitrate_delta <= contract.bitrate_tolerance
        checks["bitrate"] = bitrate_matches
        if not bitrate_matches:
            errors.append(
                f"bitrate: expected {contract.target_bitrate_mbps:.3f} Mbps +/- "
                f"{contract.bitrate_tolerance * 100:.1f}%, got "
                f"{actual_bitrate / 1_000_000 if actual_bitrate else None!r} Mbps"
            )

    observed = {
        "codec": stream.get("codec_name"),
        "width": _parse_int(stream.get("width")),
        "height": _parse_int(stream.get("height")),
        "pixel_format": stream.get("pix_fmt"),
        "color_range": stream.get("color_range"),
        "color_space": stream.get("color_space"),
        "color_transfer": stream.get("color_transfer"),
        "color_primaries": stream.get("color_primaries"),
        "fps": actual_fps,
        "duration_sec": duration,
        "frame_count": frame_count,
        "luma_murmur3": probe.get("luma_murmur3"),
        "packet_count": len(packets),
        "has_b_frames": _parse_int(stream.get("has_b_frames")),
        "keyframe_count": len(keyframe_indices),
        "keyframe_gaps_frames": keyframe_gaps,
        "video_bitrate_bps": actual_bitrate,
        "bitrate_relative_delta": bitrate_delta,
    }
    return {
        "valid": not errors,
        "contract": asdict(contract),
        "checks": checks,
        "observed": observed,
        "errors": errors,
    }


def validate_output(path: Path, contract: OutputContract) -> dict[str, Any]:
    """Run full decode/probe validation for a benchmark output."""
    try:
        if path.suffix == ".mp4" and path.is_file() and path.stat().st_size == 0:
            raise _UnfinalizedMP4("MP4 output is empty")
        probe, packets, decode_error = probe_output(path)
    except OutputValidationError as exc:
        return {
            "valid": False,
            "contract": asdict(contract),
            "checks": {},
            "observed": {},
            "errors": [INCOMPLETE_MP4] if isinstance(exc, _UnfinalizedMP4) else [str(exc)],
            **({"details": [str(exc)]} if isinstance(exc, _UnfinalizedMP4) else {}),
        }
    result = validate_output_probe(
        probe,
        packets,
        contract=contract,
        decode_error=decode_error,
    )
    # A finalized prefix must meet the *same* media contract at its actual length.
    frames = probe.get("decoded_video_frames")
    if path.suffix == ".mp4" and type(frames) is int and 0 < frames < contract.frames:
        prefix = validate_output_probe(
            probe, packets, contract=replace(contract, frames=frames), decode_error=decode_error
        )
        if prefix["valid"]:
            result["details"] = result["errors"]
            result["errors"] = [INCOMPLETE_MP4]
    return result
