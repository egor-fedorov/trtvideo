"""Shared successful run fragments for campaign and search evidence tests."""

from typing import Any

SDR_CONVERSION = {"backend": "fused-bt709-fp32", "fallback_reason": None, "nvrtc_version": "13.2"}


def stage(frames: int, *, bitrate: bool = False) -> dict[str, Any]:
    validation = {
        "valid": True,
        "errors": [],
        "checks": {
            "full_decode": True,
            "frame_count": True,
            "packet_count": True,
            **({"bitrate": True} if bitrate else {}),
        },
        "observed": {
            "frame_count": frames,
            "luma_murmur3": ["a" * 32] * frames,
            "packet_count": frames,
            "video_bitrate_bps": 60_000_000,
        },
    }
    return {"returncode": 0, "validation": validation}


def measured_stage(frames: int, *, bitrate: bool = True) -> dict[str, Any]:
    return {
        **stage(frames, bitrate=bitrate),
        "output": {"kind": "output", "size_bytes": 300 * 1024 * 1024, "sha256": "f" * 64},
    }


def telemetry() -> dict[str, Any]:
    return {
        "valid": True,
        "errors": [],
        "throttle_reasons": [],
        "sample_count": 11,
        "max_sample_gap_ms": 105,
    }
