"""Shared successful run fragments for campaign and search evidence tests."""

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from benchmarks.scripts.campaign.core import (
    EVENT_LOG_NAME,
    IMPLEMENTATIONS,
    CampaignEvent,
    append_event,
    campaign_steps,
)
from benchmarks.scripts.contracts.benchmark import VIDEO_FORMAT
from benchmarks.scripts.runtime.cpu import ChildCpuUsage

SDR_CONVERSION = {"backend": "fused-bt709-fp32", "fallback_reason": None, "nvrtc_version": "13.2"}


def stage(frames: int, *, bitrate: bool = False, variant: str = "1080p") -> dict[str, Any]:
    validation = {
        "valid": True,
        "errors": [],
        "checks": {
            **dict.fromkeys(VIDEO_FORMAT, True),
            "full_decode": True,
            "frame_count": True,
            "packet_count": True,
            "video_stream_count": True,
            "other_stream_count": True,
            "first_packet_keyframe": True,
            "pts_monotonic": True,
            "dts_monotonic": True,
            "fps": True,
            "duration": True,
            "keyframe_interval": True,
            "width": True,
            "height": True,
            **({"bitrate": True} if bitrate else {}),
        },
        "observed": {
            **VIDEO_FORMAT,
            "frame_count": frames,
            "width": 2560 if variant == "720p" else 3840,
            "height": 1440 if variant == "720p" else 2160,
            "luma_murmur3": ["a" * 32] * frames,
            "packet_count": frames,
            "fps": "24/1",
            "duration_sec": frames / 24,
            "keyframe_count": math.ceil(frames / 24),
            "keyframe_gaps_frames": [24] * ((frames - 1) // 24),
            "video_bitrate_bps": 60_000_000,
        },
    }
    return {"returncode": 0, "validation": validation}


def measured_stage(frames: int, *, bitrate: bool = True, variant: str = "1080p") -> dict[str, Any]:
    return {
        **stage(frames, bitrate=bitrate, variant=variant),
        "output": {"kind": "output", "size_bytes": 300 * 1024 * 1024, "sha256": "f" * 64},
    }


def add_tas_evidence(
    run: dict[str, Any],
    *,
    revision: str = "a" * 40,
    adapter: str = "c" * 64,
    versions: dict[str, str] | None = None,
) -> None:
    params = run["parameters"]
    if "warmup" not in run:
        run["warmup"] = stage(params["warmup_frames"])
    for name, count in (("warmup", "warmup_frames"), ("measured", "frames")):
        run[name]["validation"]["runtime_evidence"] = {
            "schema_version": 1,
            "status": "valid",
            "errors": [],
            "source_revision": revision,
            "adapter_sha256": adapter,
            "decode_method": params["decode_method"],
            "writer": params["writer"],
            "processed_frames": params[count],
            "cuda_graph": True,
            "engine_reused": True,
            "engine_sha256": run["assets"]["engine"]["sha256"],
            "onnx_sha256": run["assets"]["onnx"]["sha256"],
            "runtime": versions
            or dict.fromkeys(("python", "torch", "tensorrt", "nelux", "ffmpeg"), "test"),
        }


def cpu_usage(wall_sec: float, *, cores: float = 1, count: int = 16) -> dict[str, Any]:
    total = wall_sec * cores
    return ChildCpuUsage(
        user_time_sec=total * 0.9,
        system_time_sec=total * 0.1,
        total_time_sec=total,
        average_cores=cores,
        available_logical_cpus=count,
        capacity_percent=cores / count * 100,
    ).as_dict()


def telemetry(
    wall_sec: float = 1.0, *, frames: int = 1000, vram: float = 3000, limit: float = 350
) -> dict[str, Any]:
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
        "temperature": {"start_c": 45, "peak_c": 50},
        "memory": {"baseline_used_mib": 500, "peak_used_mib": 500 + vram, "peak_delta_mib": vram},
        "power": {
            "limit_w": limit,
            "average_w": 240,
            "energy_j": 240 * wall_sec,
            "joules_per_frame": 240 * wall_sec / frames,
            "power_cap_observed": False,
        },
    }


def tensors(preprocessing: bool, variant: str = "1080p") -> list[dict[str, Any]]:
    h, w = (720, 1280) if variant == "720p" else (1080, 1920)
    return [
        {
            "stage": stage,
            "frame_index": index,
            "status": "valid",
            "errors": [],
            "shape": [3, height, width],
            "candidate_statistics": {"min": 0, "max": 1, "outside_unit_interval_fraction": 0},
            "metrics": {
                "elements": 3 * height * width,
                "finite": True,
                "exact": True,
                "sha256_equal": True,
                "rmse": 0,
                "p99_abs": 0,
                "psnr_db": None,
            },
        }
        for index in (0, 499, 999)
        for stage, height, width in (("input", h, w), ("output", 2 * h, 2 * w))
        if stage == "input" or not preprocessing
    ]


def write_campaign_events(campaign_dir: Path, rounds: int) -> None:
    previous_finished: datetime | None = None
    events_path = campaign_dir / EVENT_LOG_NAME
    for attempt_index, step in enumerate(campaign_steps(rounds), start=1):
        started = (
            datetime(2026, 1, 1, tzinfo=UTC)
            if previous_finished is None
            else previous_finished + timedelta(seconds=10)
        )
        finished = started + timedelta(seconds=100)
        append_event(
            events_path,
            CampaignEvent(
                schema_version=1,
                attempt_index=attempt_index,
                sequence_index=step.sequence_index,
                round_index=step.round_index,
                implementation=step.implementation,
                status="completed",
                returncode=0,
                required_idle_seconds=0 if previous_finished is None else 10,
                observed_idle_seconds=0 if previous_finished is None else 10,
                started_at_utc=started.isoformat(),
                finished_at_utc=finished.isoformat(),
                duration_seconds=100,
                manifest=step.manifest_path.as_posix(),
            ),
        )
        previous_finished = finished


def monotonic_events(events: list[dict[str, Any]], *, first_duration_ns: int) -> None:
    end = 0
    for index, event in enumerate(events):
        start = end + round(event["observed_idle_seconds"] * 1e9)
        duration = first_duration_ns if index == 0 else 200_000_000_000
        event.update(
            schema_version=2,
            idle_started_ns=end,
            step_started_ns=start,
            step_finished_ns=start + duration,
            duration_seconds=duration / 1e9,
        )
        end = start + duration


def winner_reports(workload, variant, profiles, revision, captures):
    assets = {"input_sha256": "i" * 64, "onnx_sha256": "o" * 64}
    common = {
        "workload_id": workload["id"],
        "variant": variant,
        "publishable": True,
        "errors": [],
    }
    product = workload["quality"]["product_output"]
    frames = workload["clip"]["frames"]
    reports = {
        "product_output": {
            **common,
            "document_type": "product-output-parity",
            "assets": assets,
            "status": "valid",
            "frame_indices": product["frame_indices"],
            "thresholds": product["thresholds"],
            "reference": {"implementation": "trtvideo", "engine_sha256": "e" * 64},
            "comparisons": [
                {
                    "implementation": IMPLEMENTATIONS[name],
                    "engine_sha256": "e" * 64,
                    "output_sha256": name * 16,
                    "run_manifest_sha256": name * 16,
                    "status": "valid",
                    "metrics": {
                        "psnr": {"exact": False, "average_db": 45, "frames": frames},
                        "ssim": {"all": 0.99, "frames": frames},
                    },
                }
                for name in profiles
            ],
        }
    }
    model = workload["quality"]["model_space"]
    canonical = {"canonical_input_manifest_sha256": "a" * 64}
    for kind in ("inference_parity", "preprocessing_diagnostic"):
        gate = kind == "inference_parity"
        status = "valid" if gate else "complete"

        def capture(name):
            return {
                "implementation": IMPLEMENTATIONS[name],
                "engine_sha256": "e" * 64,
                "image": {"id": name, "repository_revision": revision, "source_dirty": "0"},
                "capture_manifest_sha256": captures.get(name, "a" * 64),
                "execution_profile": profiles.get(
                    name,
                    {
                        "execution_profile": "tuned",
                        "cuda_graph": False,
                        "sdr_conversion": SDR_CONVERSION,
                    },
                ),
            }

        reports[kind] = {
            **common,
            "document_type": kind.replace("_", "-"),
            "status": status,
            "acceptance_gate": gate,
            "contract_version": model["contract_version"],
            "frame_indices": model["frame_indices"],
            "execution_profile": "tuned",
            "assets": {**assets, **canonical},
            "thresholds": {"output": model["inference"]["output_thresholds"]},
            "reference": capture("trtvideo"),
            "comparisons": [
                {
                    **capture(name),
                    **canonical,
                    "status": status,
                    "tensors": tensors(not gate, variant),
                }
                for name in profiles
            ],
        }
    return reports
