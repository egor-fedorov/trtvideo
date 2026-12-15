"""Shared successful run fragments for campaign and search evidence tests."""

import math
from typing import Any

SDR_CONVERSION = {"backend": "fused-bt709-fp32", "fallback_reason": None, "nvrtc_version": "13.2"}


def stage(frames: int, *, bitrate: bool = False, variant: str = "1080p") -> dict[str, Any]:
    validation = {
        "valid": True,
        "errors": [],
        "checks": {
            "full_decode": True,
            "frame_count": True,
            "packet_count": True,
            "width": True,
            "height": True,
            **({"bitrate": True} if bitrate else {}),
        },
        "observed": {
            "frame_count": frames,
            "width": 2560 if variant == "720p" else 3840,
            "height": 1440 if variant == "720p" else 2160,
            "luma_murmur3": ["a" * 32] * frames,
            "packet_count": frames,
            "video_bitrate_bps": 60_000_000,
        },
    }
    return {"returncode": 0, "validation": validation}


def measured_stage(frames: int, *, bitrate: bool = True, variant: str = "1080p") -> dict[str, Any]:
    return {
        **stage(frames, bitrate=bitrate, variant=variant),
        "output": {"kind": "output", "size_bytes": 300 * 1024 * 1024, "sha256": "f" * 64},
    }


def telemetry(wall_sec: float = 1.0) -> dict[str, Any]:
    return {
        "valid": True,
        "errors": [],
        "throttle_reasons": [],
        "sample_count": max(3, math.ceil(wall_sec * 10) + 1),
        "max_sample_gap_ms": 105,
        "processes": {
            "max_compute_count": 1,
            "compute_count_limit": 1,
            "max_graphics_count": 0,
            "graphics_count_limit": 0,
        },
        "utilization": {"average_gpu_percent": 90},
        "memory": {"peak_delta_mib": 3000},
        "power": {"average_w": 240, "joules_per_frame": 24},
    }
