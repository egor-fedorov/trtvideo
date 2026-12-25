from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from benchmarks.scripts.campaign import run as campaign_run
from benchmarks.scripts.campaign.aggregate import (
    IMPLEMENTATIONS,
    INFERENCE_PARITY_GAP,
    PREPROCESSING_DIAGNOSTIC_GAP,
    PRODUCT_OUTPUT_GAP,
    CampaignError,
    aggregate_campaign,
)
from benchmarks.scripts.campaign.core import (
    CONFIG_NAME,
    EVENT_LOG_NAME,
    CampaignConfig,
    CampaignEvent,
    CampaignEventError,
    append_event,
    campaign_steps,
    load_campaign_config,
    load_events,
    validate_event_prefix,
    write_campaign_config,
)
from benchmarks.scripts.campaign.report import render_markdown
from benchmarks.scripts.campaign.run import CampaignRunError, run_campaign
from benchmarks.scripts.runtime.environment import sha256_file
from tests.unit.benchmarks.video_evidence import (
    SDR_CONVERSION,
    add_tas_evidence,
    cpu_usage,
    measured_stage,
    monotonic_events,
    telemetry,
    tensors,
    write_campaign_events,
)
from tests.unit.benchmarks.video_evidence import stage as video_stage
from trtvideo.video.nvcodec.encoder import NvencCbrContract


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_removed_execution_profile_is_rejected() -> None:
    with pytest.raises(CampaignEventError, match="Unknown campaign"):
        CampaignConfig.create(
            execution_profile="parity",
            implementation_arguments={"vstrt": "", "tas": ""},
        )


THRESHOLDS = {"p99_abs": 0.015686, "rmse": 0.007843, "min_psnr_db": 42.0}


def _campaign(
    root: Path,
    fps: dict[str, list[float]],
    *,
    revision: str = "revision-1",
    contract_version: int = 1,
    measured_frames: int = 1000,
    warmup_frames: int = 100,
) -> Path:
    workload_path = root / "benchmarks/workload.json"
    _write_json(
        workload_path,
        {
            "benchmark": {
                "nvml_sample_interval_ms": 100,
                "contract_version": contract_version,
                "warmup_frames": warmup_frames,
                "measured_frames": measured_frames,
                "initial_runs": 3,
                "extra_runs_on_spread": 2,
                "spread_threshold": 0.05,
                "idle_seconds": 10,
            },
            "quality": {
                "model_space": {
                    "contract_version": 3,
                    "inference": {"output_thresholds": THRESHOLDS},
                    "frame_indices": [0, 499, 999],
                },
                "product_output": {
                    "frame_indices": [0, 499, 999],
                    "thresholds": {
                        "psnr_min_db": 35.0,
                        "ssim_min": 0.95,
                    },
                    "crops": [{"name": "center"}],
                },
            },
            "clip": {
                "fps": "24/1",
                "frames": 1000,
                "variants": [
                    {
                        "name": "1080p",
                        "height": 1080,
                        "width": 1920,
                        "benchmark_output": {"height": 2160, "width": 3840, "bitrate_mbps": 60},
                    }
                ],
            },
        },
    )
    workload_sha = sha256_file(workload_path)
    campaign_dir = root / "artefacts/benchmarks/campaign"
    write_campaign_config(
        campaign_dir / CONFIG_NAME,
        CampaignConfig.create(
            execution_profile="upstream-default",
            implementation_arguments={"vstrt": "", "tas": ""},
        ),
    )
    encoder = NvencCbrContract(
        bitrate_bps=60_000_000,
        gop_frames=24,
    ).as_dict()
    for implementation, product in IMPLEMENTATIONS.items():
        for round_index, value in enumerate(fps[implementation], start=1):
            engine_sha = "shared-engine" if implementation != "tas" else "tas-engine"
            wall_time_sec = measured_frames / value
            manifest: dict[str, Any] = {
                "status": "valid",
                "run_index": 1,
                "product": product,
                "workload_id": "workload-v1",
                "benchmark_contract_version": contract_version,
                "variant": "1080p",
                "parameters": {
                    "frames": measured_frames,
                    "nvml_sample_interval_ms": 100,
                    "bitrate_validation": True,
                    "warmup_frames": warmup_frames,
                    "encoder": encoder,
                },
                "assets": {
                    "input": {"sha256": "input-sha"},
                    "onnx": {"sha256": "onnx-sha"},
                    "engine": {"sha256": engine_sha},
                    "workload_manifest": {
                        "path": "benchmarks/workload.json",
                        "sha256": workload_sha,
                    },
                },
                "environment": {
                    "gpu": {"name": "RTX 3090", "power_limit_w": 250.0},
                    "cpu": {"model": "CPU", "logical_cores": 16},
                    "image": {
                        "id": f"{implementation}-image",
                        "repository_revision": revision,
                        "source_dirty": "0",
                    },
                },
                "reproducibility": {"publishable": True, "errors": []},
                "errors": [],
                "warmup": video_stage(warmup_frames),
                "measured": {
                    **measured_stage(measured_frames),
                    "metrics": {
                        "processed_frames": measured_frames,
                        "end_to_end_fps": value,
                        "wall_time_sec": wall_time_sec,
                        "cpu": cpu_usage(wall_time_sec),
                        "lifecycle": {
                            "clock": "time.perf_counter_ns",
                            "boundary_contract": (
                                "process_start -> first_frame_completed -> "
                                "last_frame_completed -> process_exit"
                            ),
                            "instrumentation": f"{implementation}-instrumentation",
                            "startup_sec": wall_time_sec * 0.02,
                            "steady_state_frame_loop_sec": wall_time_sec * 0.95,
                            "finalize_mux_sec": wall_time_sec * 0.03,
                            "total_sec": wall_time_sec,
                            "processed_frames": measured_frames,
                            "steady_state_frames": measured_frames - 1,
                        },
                        "nvml": telemetry(
                            wall_time_sec, frames=measured_frames, vram=4000, limit=250
                        ),
                    },
                },
            }
            if implementation == "trtvideo":
                manifest["measured"]["metrics"]["lifecycle"]["sdr_conversion"] = SDR_CONVERSION
            elif implementation == "vstrt":
                manifest["parameters"].update(
                    {
                        "execution_profile": "upstream-default",
                        "vspipe_requests": "auto",
                        "num_streams": 1,
                        "vapoursynth_threads": "auto",
                        "cuda_graph": False,
                    }
                )
            elif implementation == "tas":
                manifest["parameters"].update(
                    {
                        "execution_profile": "upstream-default",
                        "decode_method": "cpu",
                        "writer": "ffmpeg",
                        "cuda_graph": True,
                    }
                )
                add_tas_evidence(manifest)
            _write_json(
                campaign_dir / implementation / f"round-{round_index:02d}" / "run-01/manifest.json",
                manifest,
            )
    rounds = len(next(iter(fps.values())))
    write_campaign_events(campaign_dir, rounds)
    return campaign_dir


def _tensor_report(root: Path, *, preprocessing: bool) -> Path:
    document_type = "preprocessing-diagnostic" if preprocessing else "inference-parity"
    status = "complete" if preprocessing else "valid"
    path = root / "artefacts/benchmarks/quality" / f"{document_type}.json"
    _write_json(
        path,
        {
            "document_type": document_type,
            "status": status,
            "publishable": True,
            "acceptance_gate": not preprocessing,
            "thresholds": {"output": THRESHOLDS},
            "contract_version": 3,
            "workload_id": "workload-v1",
            "variant": "1080p",
            "execution_profile": "upstream-default",
            "frame_indices": [0, 499, 999],
            "assets": {
                "input_sha256": "input-sha",
                "onnx_sha256": "onnx-sha",
                **({"canonical_input_manifest_sha256": "a" * 64} if not preprocessing else {}),
            },
            "reference": {
                "implementation": "trtvideo",
                "capture_manifest_sha256": "a" * 64,
                "engine_sha256": "shared-engine",
                "execution_profile": {
                    "execution_profile": "upstream-default",
                    "cuda_graph": False,
                    "sdr_conversion": SDR_CONVERSION,
                },
                "image": {
                    "id": "trtvideo-image",
                    "repository_revision": "revision-1",
                    "source_dirty": "0",
                },
            },
            "comparisons": [
                {
                    "implementation": "vs-mlrt",
                    "status": status,
                    "tensors": tensors(preprocessing),
                    "capture_manifest_sha256": "b" * 64,
                    **({"canonical_input_manifest_sha256": "a" * 64} if not preprocessing else {}),
                    "engine_sha256": "shared-engine",
                    "execution_profile": {
                        "execution_profile": "upstream-default",
                        "vspipe_requests": "auto",
                        "num_streams": 1,
                        "vapoursynth_threads": "auto",
                        "cuda_graph": False,
                    },
                    "image": {
                        "id": "vstrt-image",
                        "repository_revision": "revision-1",
                        "source_dirty": "0",
                    },
                },
                {
                    "implementation": "TheAnimeScripter",
                    "status": status,
                    "tensors": tensors(preprocessing),
                    "capture_manifest_sha256": "c" * 64,
                    **({"canonical_input_manifest_sha256": "a" * 64} if not preprocessing else {}),
                    "engine_sha256": "tas-engine",
                    "execution_profile": {
                        "execution_profile": "upstream-default",
                        "decode_method": "cpu",
                        "writer": "ffmpeg",
                        "cuda_graph": True,
                    },
                    "image": {
                        "id": "tas-image",
                        "repository_revision": "revision-1",
                        "source_dirty": "0",
                    },
                },
            ],
        },
    )
    return path


def _inference_report(root: Path) -> Path:
    return _tensor_report(root, preprocessing=False)


def _preprocessing_report(root: Path) -> Path:
    return _tensor_report(root, preprocessing=True)


def _product_output_report(root: Path, *, contract_version: int = 1) -> Path:
    report_dir = root / "artefacts/benchmarks/quality/product-output"
    report_dir.mkdir(parents=True, exist_ok=True)

    def artifact(name: str, content: bytes) -> tuple[str, str]:
        path = report_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path.relative_to(root).as_posix(), sha256_file(path)

    encoder = NvencCbrContract(
        bitrate_bps=60_000_000,
        gop_frames=24,
    ).as_dict()

    def run_manifest(
        name: str,
        *,
        product: str,
        implementation: str,
        engine_sha256: str,
    ) -> tuple[str, str]:
        path = report_dir / name
        parameters = {
            "frames": 1000,
            "warmup_frames": 100,
            "nvml_sample_interval_ms": 100,
            "bitrate_validation": True,
            "encoder": encoder,
        }
        if implementation == "vstrt":
            parameters.update(
                {
                    "execution_profile": "upstream-default",
                    "vspipe_requests": "auto",
                    "num_streams": 1,
                    "vapoursynth_threads": "auto",
                    "cuda_graph": False,
                }
            )
        elif implementation == "tas":
            parameters.update(
                {
                    "execution_profile": "upstream-default",
                    "decode_method": "cpu",
                    "writer": "ffmpeg",
                    "cuda_graph": True,
                }
            )
        manifest = {
            "status": "valid",
            "product": product,
            "workload_id": "workload-v1",
            "benchmark_contract_version": contract_version,
            "variant": "1080p",
            "parameters": parameters,
            "assets": {
                "input": {"sha256": "input-sha"},
                "onnx": {"sha256": "onnx-sha"},
                "engine": {"sha256": engine_sha256},
            },
            "environment": {
                "gpu": {"power_limit_w": 250},
                "image": {
                    "id": f"{implementation}-image",
                    "repository_revision": "revision-1",
                    "source_dirty": "0",
                },
            },
            "reproducibility": {"publishable": True, "errors": []},
            "errors": [],
            "warmup": video_stage(100),
            "measured": {
                **measured_stage(1000),
                "metrics": {
                    "end_to_end_fps": 10,
                    "wall_time_sec": 100,
                    "processed_frames": 1000,
                    "lifecycle": {"sdr_conversion": SDR_CONVERSION}
                    if implementation == "trtvideo"
                    else {},
                    "nvml": telemetry(100, limit=250),
                    "cpu": cpu_usage(100),
                },
            },
        }
        if implementation == "tas":
            add_tas_evidence(manifest)
        _write_json(
            path,
            manifest,
        )
        return path.relative_to(root).as_posix(), sha256_file(path)

    reference_manifest, reference_manifest_sha = run_manifest(
        "trtvideo/run-01/manifest.json",
        product="trtvideo",
        implementation="trtvideo",
        engine_sha256="shared-engine",
    )
    comparisons = []
    for product, implementation, engine in (
        ("vs-mlrt", "vstrt", "shared-engine"),
        ("TheAnimeScripter", "tas", "tas-engine"),
    ):
        manifest_path, run_manifest_sha = run_manifest(
            f"{implementation}/run-01/manifest.json",
            product=product,
            implementation=implementation,
            engine_sha256=engine,
        )
        metrics = {}
        for metric in ("psnr", "ssim"):
            stats_path, stats_sha = artifact(
                f"{implementation}/{metric}.stats.log",
                f"{metric} stats".encode(),
            )
            log_path, log_sha = artifact(
                f"{implementation}/{metric}.ffmpeg.log",
                f"{metric} log".encode(),
            )
            metrics[metric] = {
                "frames": 1000,
                **({"exact": False, "average_db": 45.0} if metric == "psnr" else {"all": 0.99}),
                "stats_path": stats_path,
                "stats_sha256": stats_sha,
                "ffmpeg_log": log_path,
                "ffmpeg_log_sha256": log_sha,
            }
        comparisons.append(
            {
                "implementation": product,
                "status": "valid",
                "engine_sha256": engine,
                "run_manifest": manifest_path,
                "output_sha256": "f" * 64,
                "run_manifest_sha256": run_manifest_sha,
                "metrics": metrics,
            }
        )

    visual_crops = {}
    for implementation, directory in (
        ("trtvideo", "trtvideo"),
        ("vs-mlrt", "vstrt"),
        ("TheAnimeScripter", "tas"),
    ):
        crops = []
        for frame_index in (0, 499, 999):
            crop_path, checksum = artifact(
                f"crops/{directory}/frame-{frame_index:06d}.center.png",
                f"{implementation} {frame_index}".encode(),
            )
            crops.append(
                {
                    "frame_index": frame_index,
                    "crop": "center",
                    "path": crop_path,
                    "sha256": checksum,
                }
            )
        visual_crops[implementation] = crops

    report_path = report_dir / "product-output-parity.json"
    _write_json(
        report_path,
        {
            "document_type": "product-output-parity",
            "status": "valid",
            "publishable": True,
            "workload_id": "workload-v1",
            "variant": "1080p",
            "frame_indices": [0, 499, 999],
            "thresholds": {
                "psnr_min_db": 35.0,
                "ssim_min": 0.95,
            },
            "assets": {
                "input_sha256": "input-sha",
                "onnx_sha256": "onnx-sha",
            },
            "reference": {
                "implementation": "trtvideo",
                "engine_sha256": "shared-engine",
                "run_manifest": reference_manifest,
                "output_sha256": "f" * 64,
                "run_manifest_sha256": reference_manifest_sha,
            },
            "comparisons": comparisons,
            "visual_crops": visual_crops,
        },
    )
    return report_path


def test_aggregate_campaign_builds_acceptance_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )

    summary = aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)

    assert summary["status"] == "valid"
    for row in summary["rounds"]:
        assert row["manifest_sha256"] == {
            k: sha256_file(tmp_path / path) for k, path in row["manifests"].items()
        }
    assert summary["benchmark_contract_version"] == 1
    assert summary["publishable"] is False
    assert summary["publication"]["errors"] == [
        INFERENCE_PARITY_GAP,
        PREPROCESSING_DIAGNOSTIC_GAP,
        PRODUCT_OUTPUT_GAP,
    ]
    assert summary["needs_extra_runs"] is False
    assert summary["execution_profile"] == "upstream-default"
    assert summary["participants"] == ["trtvideo", "vstrt", "tas"]
    assert summary["execution"]["runner_arguments"] == {"vstrt": "", "tas": ""}
    assert summary["parameters"]["sdr_conversion"] == SDR_CONVERSION
    assert summary["parameters"]["execution_profiles"]["tas"] == {
        "execution_profile": "upstream-default",
        "decode_method": "cpu",
        "writer": "ffmpeg",
        "cuda_graph": True,
    }
    assert summary["implementations"]["tas"]["product"] == "TheAnimeScripter"
    assert summary["implementations"]["tas"]["engine_sha256"] == "tas-engine"
    assert summary["parameters"]["rounds"] == 3
    assert summary["parameters"]["execution_profiles"]["vstrt"] == {
        "execution_profile": "upstream-default",
        "vspipe_requests": "auto",
        "num_streams": 1,
        "vapoursynth_threads": "auto",
        "cuda_graph": False,
    }
    assert summary["implementations"]["trtvideo"]["statistics"]["median_fps"] == 10.0
    assert summary["implementations"]["trtvideo"]["statistics"]["median_cpu_cores"] == 1.0
    assert summary["implementations"]["trtvideo"]["statistics"]["median_startup_sec"] == 2.0
    assert summary["implementations"]["vstrt"]["relative_to_trtvideo_percent"] == pytest.approx(
        -10.0
    )


def test_aggregate_campaign_accepts_matching_inference_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )

    summary = aggregate_campaign(
        campaign_dir,
        root=tmp_path,
        idle_seconds=10,
        inference_report=_inference_report(tmp_path),
    )

    assert summary["publication"]["errors"] == [
        PREPROCESSING_DIAGNOSTIC_GAP,
        PRODUCT_OUTPUT_GAP,
    ]
    assert summary["quality"]["inference_parity"]["status"] == "valid"


def test_aggregate_campaign_is_publishable_with_all_quality_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )

    summary = aggregate_campaign(
        campaign_dir,
        root=tmp_path,
        idle_seconds=10,
        inference_report=_inference_report(tmp_path),
        preprocessing_report=_preprocessing_report(tmp_path),
        product_output_report=_product_output_report(tmp_path),
    )

    assert summary["publishable"] is True
    assert summary["publication"] == {
        "ready": True,
        "errors": [],
        "warnings": [],
    }
    assert summary["quality"]["product_output"]["status"] == "valid"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("parameters.bitrate_validation", False),
        ("parameters.nvml_sample_interval_ms", 10000),
        ("measured.validation.observed.fps", "60/1"),
        ("warmup.validation.observed.duration_sec", 1.0),
        ("measured.validation.observed.keyframe_count", 1),
        ("measured.validation.observed.keyframe_gaps_frames", [2] * 41),
        ("measured.validation.observed.keyframe_gaps_frames", [23] * 41),
        ("measured.metrics.nvml.temperature.peak_c", 999),
        ("measured.metrics.nvml.power.limit_w", 275),
        ("measured.metrics.nvml.power.power_cap_observed", True),
        ("measured.metrics.nvml.memory.peak_delta_mib", 9000),
        ("errors", ["failure"]),
        ("warmup.returncode", 1),
        ("warmup.validation.valid", False),
        ("measured.returncode", 1),
        ("measured.timeout_seconds", 20),
        ("measured.metrics.end_to_end_fps", 100),
        ("measured.metrics.lifecycle.sdr_conversion", None),
        ("measured.metrics.lifecycle.sdr_conversion.nvrtc_version", None),
        ("measured.metrics.lifecycle.sdr_conversion.nvrtc_version", "13.3"),
        ("measured.metrics.lifecycle.sdr_conversion.fallback_reason", "nvrtc-unavailable"),
        ("measured.metrics.processed_frames", 999),
        ("measured.validation.valid", False),
        ("measured.validation.checks.bitrate", False),
        ("measured.validation.observed.video_bitrate_bps", 1),
        ("measured.validation.observed.luma_murmur3", None),
        ("measured.validation.observed.luma_murmur3", ["a" * 32] * 999),
        ("measured.validation.observed.luma_murmur3", ["z" * 32] * 1000),
        ("measured.validation.observed.packet_count", 1),
        ("measured.validation.observed.frame_count", 1),
        ("measured.validation.observed.width", 1),
        ("warmup.validation.observed.height", 1440),
        ("warmup.validation.observed.color_range", "pc"),
        ("measured.validation.observed.color_range", "pc"),
        ("measured.validation.observed.color_space", "bt470bg"),
        ("measured.validation.observed.color_transfer", "unknown"),
        ("measured.validation.observed.color_primaries", None),
        ("measured.validation.observed.codec", "hevc"),
        ("measured.validation.observed.pixel_format", "yuv444p"),
        ("measured.validation.observed.has_b_frames", False),
        ("measured.metrics.cpu.user_time_sec", 80),
        ("measured.metrics.cpu.system_time_sec", -1),
        ("measured.metrics.cpu.total_time_sec", 2),
        ("measured.metrics.cpu.average_cores", 12),
        ("measured.metrics.cpu.capacity_percent", 25),
        ("measured.metrics.cpu.average_cores", -20),
        ("measured.metrics.cpu.capacity_percent", 101),
        ("measured.metrics.nvml.sample_count", 3),
        ("measured.metrics.nvml.processes.max_graphics_count", 1),
        ("measured.metrics.nvml.processes.max_compute_count", 2),
        ("measured.metrics.nvml.processes.compute_count_limit", 2),
        ("measured.metrics.nvml.processes.max_compute_count", False),
        ("measured.metrics.nvml.utilization.average_gpu_percent", 101),
        ("measured.metrics.nvml.power.average_w", -900),
        ("measured.metrics.nvml.power.average_w", 200),
        ("measured.metrics.nvml.power.energy_j", 12000),
        ("measured.metrics.nvml.power.energy_j", None),
        ("measured.metrics.nvml.power.joules_per_frame", 9999),
        ("measured.metrics.nvml.power.joules_per_frame", -1),
        ("measured.metrics.nvml.memory.peak_delta_mib", -1),
        ("measured.output.sha256", None),
        ("measured.output.size_bytes", 0),
        ("measured.metrics.nvml.valid", False),
        ("measured.metrics.nvml.errors", ["failure"]),
        ("measured.metrics.nvml.throttle_reasons", ["hw_thermal_slowdown"]),
        ("measured.metrics.nvml.max_sample_gap_ms", 501),
        ("measured.metrics.nvml.memory.peak_delta_mib", float("nan")),
        ("measured.metrics.nvml.power.average_w", float("inf")),
    ],
)
def test_campaign_rechecks_each_measurement(tmp_path, field, value):
    campaign = _campaign(tmp_path, {name: [10] * 3 for name in IMPLEMENTATIONS})
    path = campaign / "trtvideo/round-01/run-01/manifest.json"
    manifest = json.loads(path.read_text())
    target = manifest
    *keys, key = field.split(".")
    for part in keys:
        target = target[part]
    target[key] = value
    _write_json(path, manifest)
    with pytest.raises(CampaignError):
        aggregate_campaign(campaign, root=tmp_path, idle_seconds=10)


@pytest.mark.parametrize(
    "flag",
    [
        "fps",
        "duration",
        "keyframe_interval",
        "first_packet_keyframe",
        "pts_monotonic",
        "dts_monotonic",
    ],
)
def test_campaign_requires_retained_media_checks(tmp_path, flag):
    campaign = _campaign(tmp_path, {name: [10] * 3 for name in IMPLEMENTATIONS})
    path = campaign / "trtvideo/round-01/run-01/manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["measured"]["validation"]["checks"][flag]
    _write_json(path, manifest)
    with pytest.raises(CampaignError, match="media checks"):
        aggregate_campaign(campaign, root=tmp_path, idle_seconds=10)


def test_campaign_accepts_consistent_power_cap_and_rounding(tmp_path):
    campaign = _campaign(tmp_path, {name: [10] * 3 for name in IMPLEMENTATIONS})
    path = campaign / "trtvideo/round-01/run-01/manifest.json"
    manifest = json.loads(path.read_text())
    measured = manifest["measured"]
    measured["validation"]["observed"]["duration_sec"] += 1 / 24
    nvml = measured["metrics"]["nvml"]
    nvml["throttle_reasons"] = ["sw_power_cap"]
    nvml["power"]["power_cap_observed"] = True
    nvml["memory"].update(peak_delta_mib=9000, peak_used_mib=9500)
    _write_json(path, manifest)
    assert aggregate_campaign(campaign, root=tmp_path, idle_seconds=10)["status"] == "valid"


def test_campaign_rejects_negative_phase_even_when_durations_add_up(tmp_path):
    campaign = _campaign(tmp_path, {name: [10] * 3 for name in IMPLEMENTATIONS})
    path = campaign / "trtvideo/round-01/run-01/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["measured"]["metrics"]["lifecycle"].update(
        startup_sec=-4, steady_state_frame_loop_sec=101, finalize_mux_sec=3
    )
    _write_json(path, manifest)
    with pytest.raises(CampaignError, match="non-negative"):
        aggregate_campaign(campaign, root=tmp_path, idle_seconds=10)


def test_campaign_accepts_zero_duration_and_rounding_in_derived_metrics(tmp_path):
    campaign = _campaign(tmp_path, {name: [10] * 3 for name in IMPLEMENTATIONS})
    path = campaign / "trtvideo/round-01/run-01/manifest.json"
    manifest = json.loads(path.read_text())
    metrics = manifest["measured"]["metrics"]
    metrics["lifecycle"].update(startup_sec=0, steady_state_frame_loop_sec=97)
    metrics["nvml"]["power"]["joules_per_frame"] += 1e-10
    metrics["cpu"]["average_cores"] -= 1e-10
    _write_json(path, manifest)
    summary = aggregate_campaign(campaign, root=tmp_path, idle_seconds=10)
    assert summary["implementations"]["trtvideo"]["statistics"]["median_fps"] == 10


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        ("psnr", {"average_db": 1}),
        ("psnr", {"average_db": float("inf")}),
        ("psnr", {"frames": 1}),
        ("psnr", {"exact": True}),
        ("ssim", {"all": 0.1}),
        ("ssim", {"all": float("nan")}),
        ("ssim", {"frames": 1}),
    ],
)
def test_campaign_rechecks_mp4_metrics(tmp_path, name, changes):
    campaign = _campaign(tmp_path, {p: [10] * 3 for p in IMPLEMENTATIONS})
    path = _product_output_report(tmp_path)
    report = json.loads(path.read_text())
    report["comparisons"][0]["metrics"][name].update(changes)
    _write_json(path, report)
    with pytest.raises(CampaignError):
        aggregate_campaign(campaign, root=tmp_path, idle_seconds=10, product_output_report=path)


@pytest.mark.parametrize("retained", [False, True])
def test_campaign_rejects_luma_drift_even_with_valid_timing_and_quality(tmp_path, retained):
    campaign = _campaign(tmp_path, {name: [10] * 3 for name in IMPLEMENTATIONS})
    report_path = _product_output_report(tmp_path)
    report = json.loads(report_path.read_text())
    record = report["comparisons"][1]
    path = (
        tmp_path / record["run_manifest"]
        if retained
        else campaign / "tas/round-02/run-01/manifest.json"
    )
    manifest = json.loads(path.read_text())
    manifest["measured"]["validation"]["observed"]["luma_murmur3"][2] = "b" * 32
    _write_json(path, manifest)
    if retained:
        record["run_manifest_sha256"] = sha256_file(path)
        _write_json(report_path, report)
    with pytest.raises(
        CampaignError, match="decoded luma differs on 1/1000 frames; first zero-based index 2"
    ):
        aggregate_campaign(
            campaign, root=tmp_path, idle_seconds=10, product_output_report=report_path
        )


def test_different_implementations_do_not_have_to_match_luma(tmp_path):
    campaign = _campaign(tmp_path, {name: [10] * 3 for name in IMPLEMENTATIONS})
    for path in (campaign / "tas").glob("round-*/run-01/manifest.json"):
        manifest = json.loads(path.read_text())
        manifest["measured"]["validation"]["observed"]["luma_murmur3"][2] = "b" * 32
        _write_json(path, manifest)
    runs = aggregate_campaign(campaign, root=tmp_path, idle_seconds=10)["implementations"]
    assert (
        runs["tas"]["luma_murmur3_sequence_sha256"]
        != runs["trtvideo"]["luma_murmur3_sequence_sha256"]
    )


def test_campaign_accepts_exact_product_output(tmp_path):
    campaign = _campaign(tmp_path, {p: [10] * 3 for p in IMPLEMENTATIONS})
    path = _product_output_report(tmp_path)
    report = json.loads(path.read_text())
    metrics = report["comparisons"][0]["metrics"]
    metrics["psnr"].update(exact=True, average_db=None)
    metrics["ssim"]["all"] = 1.0
    _write_json(path, report)
    summary = aggregate_campaign(
        campaign, root=tmp_path, idle_seconds=10, product_output_report=path
    )
    assert summary["quality"]["product_output"]["status"] == "valid"


@pytest.mark.parametrize(
    "fault",
    [
        "shape",
        "elements",
        "missing",
        "duplicate",
        "input",
        "threshold",
        "rmse",
        "psnr_db",
        "p99_abs",
        "exact",
        "finite",
    ],
)
def test_campaign_rechecks_tensor_measurements(tmp_path, fault):
    campaign = _campaign(tmp_path, {p: [10] * 3 for p in IMPLEMENTATIONS})
    path = _inference_report(tmp_path)
    report = json.loads(path.read_text())
    tensors = report["comparisons"][0]["tensors"]
    output = tensors[1]
    if fault == "threshold":
        report["thresholds"]["output"]["rmse"] = 1
    elif fault == "input":
        tensors[0]["metrics"]["sha256_equal"] = False
    elif fault == "shape":
        output["shape"] = [3, 3840, 2160]
    elif fault == "missing":
        tensors.pop()
    elif fault == "duplicate":
        tensors[0] = output
    else:
        metrics = output["metrics"]
        metrics.update(exact=False, rmse=0.001, p99_abs=0.001, psnr_db=60)
        metrics[fault] = {"exact": True, "finite": False}.get(fault, 1)
    _write_json(path, report)
    with pytest.raises(CampaignError):
        aggregate_campaign(campaign, root=tmp_path, idle_seconds=10, inference_report=path)


def test_product_output_quality_keeps_full_clip_for_shorter_campaign(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
        contract_version=2,
        measured_frames=400,
        warmup_frames=30,
    )

    summary = aggregate_campaign(
        campaign_dir,
        root=tmp_path,
        idle_seconds=10,
        inference_report=_inference_report(tmp_path),
        preprocessing_report=_preprocessing_report(tmp_path),
        product_output_report=_product_output_report(
            tmp_path,
            contract_version=2,
        ),
    )

    assert summary["publishable"] is True
    assert summary["benchmark_contract_version"] == 2
    assert summary["parameters"]["measured_frames"] == 400
    assert summary["quality"]["product_output"]["status"] == "valid"


def test_aggregate_campaign_rejects_inference_engine_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )
    report_path = _inference_report(tmp_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["comparisons"][1]["engine_sha256"] = "other-engine"
    _write_json(report_path, report)

    with pytest.raises(CampaignError, match="TheAnimeScripter engine"):
        aggregate_campaign(
            campaign_dir,
            root=tmp_path,
            idle_seconds=10,
            inference_report=report_path,
        )


@pytest.mark.parametrize(
    "index,key,value,product",
    [(0, "num_streams", 2, "vs-mlrt"), (1, "writer", "nelux", "TheAnimeScripter")],
)
def test_aggregate_campaign_rejects_inference_profile_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    index: int,
    key: str,
    value: Any,
    product: str,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )
    report_path = _inference_report(tmp_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["comparisons"][index]["execution_profile"][key] = value
    _write_json(report_path, report)

    with pytest.raises(CampaignError, match=f"{product} execution profile"):
        aggregate_campaign(
            campaign_dir,
            root=tmp_path,
            idle_seconds=10,
            inference_report=report_path,
        )


def test_aggregate_campaign_rejects_inference_image_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )
    report_path = _inference_report(tmp_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["comparisons"][0]["image"]["id"] = "other-image"
    _write_json(report_path, report)

    with pytest.raises(CampaignError, match="vs-mlrt image"):
        aggregate_campaign(
            campaign_dir,
            root=tmp_path,
            idle_seconds=10,
            inference_report=report_path,
        )


def test_aggregate_campaign_rejects_product_output_image_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )
    report_path = _product_output_report(tmp_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest_path = tmp_path / report["comparisons"][0]["run_manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["environment"]["image"]["id"] = "other-image"
    _write_json(manifest_path, manifest)
    report["comparisons"][0]["run_manifest_sha256"] = sha256_file(manifest_path)
    _write_json(report_path, report)

    with pytest.raises(CampaignError, match="vs-mlrt run changed image"):
        aggregate_campaign(
            campaign_dir,
            root=tmp_path,
            idle_seconds=10,
            product_output_report=report_path,
        )


@pytest.mark.parametrize("index,key,value", [(0, "num_streams", 2), (1, "writer", "nelux")])
def test_aggregate_campaign_rejects_product_output_profile_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    index: int,
    key: str,
    value: Any,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )
    report_path = _product_output_report(tmp_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest_path = tmp_path / report["comparisons"][index]["run_manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["parameters"][key] = value
    _write_json(manifest_path, manifest)
    report["comparisons"][index]["run_manifest_sha256"] = sha256_file(manifest_path)
    _write_json(report_path, report)

    with pytest.raises(CampaignError, match="changed execution profile"):
        aggregate_campaign(
            campaign_dir,
            root=tmp_path,
            idle_seconds=10,
            product_output_report=report_path,
        )


def test_aggregate_campaign_requests_two_extra_rounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 12.0, 8.0],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )

    summary = aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)

    assert summary["status"] == "needs-extra-runs"
    assert summary["needs_extra_runs"] is True
    assert summary["unstable_implementations"] == ["trtvideo"]


def test_aggregate_campaign_rejects_mixed_revisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )
    path = campaign_dir / "tas/round-02/run-01/manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["environment"]["image"]["repository_revision"] = "other-revision"
    _write_json(path, manifest)

    with pytest.raises(CampaignError, match="repository revision"):
        aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)


def test_aggregate_campaign_rejects_mixed_benchmark_contract_versions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )
    path = campaign_dir / "vstrt/round-02/run-01/manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["benchmark_contract_version"] = 2
    _write_json(path, manifest)

    with pytest.raises(CampaignError, match="benchmark contract version"):
        aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)


def test_aggregate_campaign_rejects_mixed_execution_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )
    path = campaign_dir / "vstrt/round-02/run-01/manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["parameters"]["num_streams"] = 2
    _write_json(path, manifest)

    with pytest.raises(CampaignError, match="execution profile changed"):
        aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)


def test_aggregate_campaign_rejects_requested_profile_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )

    with pytest.raises(CampaignError, match="does not match aggregation request"):
        aggregate_campaign(
            campaign_dir,
            root=tmp_path,
            idle_seconds=10,
            execution_profile="tuned",
        )


def test_aggregate_campaign_rejects_different_cpu_accounting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )
    path = campaign_dir / "tas/round-02/run-01/manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    metrics = manifest["measured"]["metrics"]
    metrics["cpu"] = cpu_usage(metrics["wall_time_sec"], count=8)
    _write_json(path, manifest)

    with pytest.raises(CampaignError, match="CPU accounting"):
        aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)


def test_aggregate_campaign_requires_execution_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )
    (campaign_dir / EVENT_LOG_NAME).unlink()

    with pytest.raises(CampaignError, match="execution log"):
        aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)


@pytest.mark.parametrize("duration_ns", [1_000_000_000, 99_999_999_999, 100_000_000_000])
def test_campaign_checks_process_within_monotonic_step(tmp_path, duration_ns):
    campaign = _campaign(tmp_path, {name: [10] * 3 for name in IMPLEMENTATIONS})
    path = campaign / EVENT_LOG_NAME
    events = [json.loads(line) for line in path.read_text().splitlines()]
    monotonic_events(events, first_duration_ns=duration_ns)
    path.write_text("".join(f"{json.dumps(event)}\n" for event in events))
    if duration_ns == 1_000_000_000:
        with pytest.raises(CampaignError, match="does not cover measured process"):
            aggregate_campaign(campaign, root=tmp_path, idle_seconds=10)
    else:
        aggregate_campaign(campaign, root=tmp_path, idle_seconds=10)


def test_aggregate_campaign_rejects_unobserved_idle_interval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )
    events_path = campaign_dir / EVENT_LOG_NAME
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    events[1]["observed_idle_seconds"] = 0
    events_path.write_text(
        "".join(f"{json.dumps(event)}\n" for event in events),
        encoding="utf-8",
    )

    with pytest.raises(CampaignError, match="idle interval"):
        aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)


@pytest.mark.parametrize("clock_jump_hours", [-2, 2])
def test_resumed_step_observes_full_monotonic_idle_despite_utc_jump(
    tmp_path, monkeypatch, clock_jump_hours
):
    steps = campaign_steps(3)
    utc = datetime(2026, 1, 1, tzinfo=UTC)
    previous = CampaignEvent(
        schema_version=1,
        attempt_index=1,
        sequence_index=1,
        round_index=1,
        implementation=steps[0].implementation,
        status="completed",
        returncode=0,
        required_idle_seconds=0,
        observed_idle_seconds=0,
        duration_seconds=1,
        started_at_utc=(utc - timedelta(seconds=1)).isoformat(),
        finished_at_utc=utc.isoformat(),
        manifest=steps[0].manifest_path.as_posix(),
    )
    ns = 1_000_000_000
    waits = []

    def sleep(seconds):
        nonlocal ns
        waits.append(seconds)
        ns += int(seconds * 1e9)

    def run(who, index):
        nonlocal ns
        ns += 5_000_000_000
        return 0

    wall = iter([utc + timedelta(hours=clock_jump_hours), utc - timedelta(hours=3)])
    monkeypatch.setattr(campaign_run, "_utc_now", lambda: next(wall))
    monkeypatch.setattr(campaign_run.time, "monotonic_ns", lambda: ns)
    monkeypatch.setattr(campaign_run.time, "sleep", sleep)
    monkeypatch.setattr(campaign_run, "_manifest_is_valid", lambda path: True)
    event = campaign_run._run_step(
        steps[1],
        attempt_index=2,
        previous=previous,
        campaign_dir=tmp_path,
        run_round=run,
        idle_seconds=10,
    )
    assert waits == [10]
    assert event.observed_idle_seconds == 10 and event.duration_seconds == 5
    log = tmp_path / EVENT_LOG_NAME
    for entry in (previous, event):
        append_event(log, entry)
    assert validate_event_prefix(load_events(log), idle_seconds=10) == [previous, event]
    with pytest.raises(CampaignEventError, match="monotonic"):
        CampaignEvent.from_dict({**event.as_dict(), "step_started_ns": None})
    with pytest.raises(CampaignEventError, match="durations disagree"):
        CampaignEvent.from_dict({**event.as_dict(), "observed_idle_seconds": 100})
    # A resumed v2 step must not overlap a previous one even when UTC jumps.
    first = CampaignEvent.from_dict(
        {
            **previous.as_dict(),
            "schema_version": 2,
            "idle_started_ns": ns,
            "step_started_ns": ns,
            "step_finished_ns": ns + 1_000_000_000,
        }
    )
    with pytest.raises(CampaignEventError, match="overlap"):
        validate_event_prefix([first, event], idle_seconds=10)


def test_aggregate_campaign_rejects_declared_order_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9],
            "vstrt": [9.0, 9.1, 8.9],
            "tas": [8.8, 8.9, 8.7],
        },
    )
    events_path = campaign_dir / EVENT_LOG_NAME
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    events[1]["implementation"] = "tas"
    events_path.write_text(
        "".join(f"{json.dumps(event)}\n" for event in events),
        encoding="utf-8",
    )

    with pytest.raises(CampaignError, match="implementation"):
        aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)


def test_aggregate_campaign_accepts_complete_five_round_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9, 10.0, 10.1],
            "vstrt": [9.0, 9.1, 8.9, 9.0, 9.1],
            "tas": [8.8, 8.9, 8.7, 8.8, 8.9],
        },
    )

    summary = aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)

    assert summary["status"] == "valid"
    assert summary["parameters"]["rounds"] == 5
    assert summary["rounds"][3]["order"] == ["tas", "vstrt", "trtvideo"]


def test_aggregate_campaign_accepts_four_of_five_consensus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    vstrt_fps = [
        9.206078920416692,
        9.776448783606835,
        9.418761837122538,
        9.348216376211594,
        9.215761747924864,
    ]
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [25.1, 25.0, 24.9, 25.1, 25.0],
            "vstrt": vstrt_fps,
            "tas": [9.3, 9.2, 9.1, 9.3, 9.2],
        },
    )

    summary = aggregate_campaign(
        campaign_dir,
        root=tmp_path,
        idle_seconds=10,
        inference_report=_inference_report(tmp_path),
        preprocessing_report=_preprocessing_report(tmp_path),
        product_output_report=_product_output_report(tmp_path),
    )

    result = summary["implementations"]["vstrt"]
    stability = result["stability"]
    assert summary["status"] == "valid"
    assert summary["publishable"] is True
    assert summary["unstable_implementations"] == []
    assert summary["stable_with_outlier_implementations"] == ["vstrt"]
    assert result["statistics"]["values_fps"] == vstrt_fps
    assert result["statistics"]["median_fps"] == vstrt_fps[3]
    assert stability["status"] == "stable-with-one-outlier"
    assert stability["full_relative_spread"] == pytest.approx(0.0610137635)
    assert stability["consensus"]["rounds"] == [1, 3, 4, 5]
    assert stability["consensus"]["relative_spread"] == pytest.approx(0.0229, abs=1e-4)
    assert stability["outlier"] == {
        "round": 2,
        "fps": vstrt_fps[1],
    }
    assert len(summary["publication"]["warnings"]) == 1
    markdown = render_markdown(summary)
    assert "stable-with-one-outlier" in markdown
    assert "round 2: 9.776 FPS" in markdown


def test_aggregate_campaign_rejects_five_runs_without_consensus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {
            "trtvideo": [10.0, 10.1, 9.9, 10.0, 10.1],
            "vstrt": [8.0, 9.0, 10.0, 11.0, 12.0],
            "tas": [8.8, 8.9, 8.7, 8.8, 8.9],
        },
    )

    summary = aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)

    stability = summary["implementations"]["vstrt"]["stability"]
    assert summary["status"] == "unstable"
    assert summary["publishable"] is False
    assert summary["unstable_implementations"] == ["vstrt"]
    assert summary["stable_with_outlier_implementations"] == []
    assert stability["status"] == "unstable"
    assert stability["consensus"]["accepted"] is False
    assert stability["outlier"] is None


def test_campaign_coordinator_records_actual_rotation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    campaign_dir = tmp_path / "artefacts/benchmarks/campaign"
    benchmarks_dir = tmp_path / "benchmarks"
    benchmarks_dir.mkdir()

    def round_run(implementation, round_index):
        path = campaign_dir / implementation / f"round-{round_index:02d}" / "run-01/manifest.json"
        _write_json(path, {"status": "valid"})
        path.with_name("warmup.mp4").touch()
        path.with_name("output.mp4").touch()
        return 0

    config = CampaignConfig.create(
        execution_profile="upstream-default",
        implementation_arguments={"vstrt": "", "tas": "--decode-method cpu --writer ffmpeg"},
    )
    assert (
        run_campaign(
            campaign_dir,
            config=config,
            idle_seconds=0,
            resume=False,
            run_round=round_run,
            aggregate=lambda extra: 0,
        )
        == 0
    )
    events = load_events(campaign_dir / EVENT_LOG_NAME)

    assert [event.implementation for event in events] == [
        step.implementation for step in campaign_steps(3)
    ]
    assert all(event.status == "completed" for event in events)
    assert not list(campaign_dir.rglob("warmup.mp4"))
    assert len(list(campaign_dir.rglob("output.mp4"))) == len(events)
    config = json.loads((campaign_dir / CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["execution_profile"] == "upstream-default"
    assert config["schema_version"] == 2
    assert config["participants"] == ["trtvideo", "vstrt", "tas"]
    assert config["implementation_arguments"] == {
        "vstrt": "",
        "tas": "--decode-method cpu --writer ffmpeg",
    }
    output = capsys.readouterr().out
    assert "[campaign 1/9] trtvideo, round 1/3" in output
    assert "[campaign 9/9] vstrt, round 3/3" in output


def test_campaign_keeps_failed_warmup_for_diagnosis(tmp_path):
    def fail(implementation, round_index):
        path = tmp_path / implementation / f"round-{round_index:02d}/run-01/manifest.json"
        _write_json(path, {"status": "invalid"})
        path.with_name("warmup.mp4").touch()
        return 2

    with pytest.raises(CampaignRunError, match="round 1 failed"):
        run_campaign(
            tmp_path,
            config=CampaignConfig.create(
                execution_profile="upstream-default",
                implementation_arguments={"vstrt": "", "tas": ""},
            ),
            idle_seconds=0,
            resume=False,
            run_round=fail,
            aggregate=lambda extra: pytest.fail("invalid campaign"),
        )
    assert (tmp_path / "trtvideo/round-01/run-01/warmup.mp4").exists()


def test_campaign_coordinator_runs_extra_rounds_from_aggregate_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    campaign_dir = tmp_path / "artefacts/benchmarks/campaign"
    benchmarks_dir = tmp_path / "benchmarks"
    benchmarks_dir.mkdir()
    aggregate_calls = 0

    def aggregate(extra):
        nonlocal aggregate_calls
        aggregate_calls += 1
        assert extra == (aggregate_calls == 1)
        return 3 if extra else 0

    def round_run(implementation, round_index):
        _write_json(
            campaign_dir / implementation / f"round-{round_index:02d}" / "run-01/manifest.json",
            {"status": "valid"},
        )
        return 0

    config = CampaignConfig.create(
        execution_profile="upstream-default", implementation_arguments={"vstrt": "", "tas": ""}
    )
    assert (
        run_campaign(
            campaign_dir,
            config=config,
            idle_seconds=0,
            resume=False,
            run_round=round_run,
            aggregate=aggregate,
        )
        == 0
    )
    events = load_events(campaign_dir / EVENT_LOG_NAME)

    assert aggregate_calls == 2
    assert len(events) == len(campaign_steps(5))
    assert events[-1].round_index == 5


@pytest.mark.parametrize("implementation", ["vstrt", "tas"])
def test_campaign_coordinator_rejects_changed_profile_arguments_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    implementation: str,
) -> None:
    campaign_dir = tmp_path / "artefacts/benchmarks/campaign"
    benchmarks_dir = tmp_path / "benchmarks"
    benchmarks_dir.mkdir()
    write_campaign_config(
        campaign_dir / CONFIG_NAME,
        CampaignConfig.create(
            execution_profile="tuned",
            implementation_arguments={
                "vstrt": "--requests auto --num-streams 2",
                "tas": "--decode-method nvdec --writer nelux",
            },
        ),
    )
    changed = {
        "vstrt": "--requests auto --num-streams 2",
        "tas": "--decode-method nvdec --writer nelux",
    }
    changed[implementation] += " changed"
    config = CampaignConfig.create(execution_profile="tuned", implementation_arguments=changed)
    with pytest.raises(CampaignRunError, match="runner arguments changed"):
        run_campaign(
            campaign_dir,
            config=config,
            resume=True,
            idle_seconds=0,
            run_round=pytest.fail,
            aggregate=pytest.fail,
        )


def test_campaign_config_roundtrip_records_participants_and_arguments(tmp_path: Path) -> None:
    config = CampaignConfig.create(
        execution_profile="tuned",
        implementation_arguments={
            "vstrt": " --num-streams 3 ",
            "tas": " --decode-method nvdec --writer nelux ",
        },
    )
    path = tmp_path / CONFIG_NAME
    write_campaign_config(path, config)

    assert load_campaign_config(path) == config
    assert config.as_dict() == {
        "schema_version": 2,
        "execution_profile": "tuned",
        "participants": ["trtvideo", "vstrt", "tas"],
        "implementation_arguments": {
            "vstrt": "--num-streams 3",
            "tas": "--decode-method nvdec --writer nelux",
        },
    }


@pytest.mark.parametrize(
    "participants",
    [
        ["trtvideo", "vstrt", "vsgan"],
        ["trtvideo", "tas", "vstrt"],
        ["trtvideo", "vstrt", "vstrt"],
        ["trtvideo", "vstrt"],
        "trtvideo,vstrt,tas",
    ],
)
def test_campaign_config_rejects_changed_participants(participants: Any) -> None:
    document = CampaignConfig.create(
        execution_profile="tuned", implementation_arguments={"vstrt": "", "tas": ""}
    ).as_dict()
    document["participants"] = participants

    with pytest.raises(CampaignEventError, match="participants"):
        CampaignConfig.from_dict(document)


@pytest.mark.parametrize(
    "arguments", [{"vstrt": ""}, {"vstrt": "", "vsgan": ""}, {"vstrt": "", "tas": None}]
)
def test_campaign_config_requires_arguments_for_each_external(arguments: Any) -> None:
    with pytest.raises(CampaignEventError, match="arguments"):
        CampaignConfig.create(execution_profile="tuned", implementation_arguments=arguments)


def test_campaign_coordinator_rejects_legacy_resume_before_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign_dir = tmp_path / "campaign"
    _write_json(
        campaign_dir / CONFIG_NAME,
        {
            "schema_version": 1,
            "execution_profile": "tuned",
            "vstrt_arguments": "",
            "vsgan_arguments": "",
        },
    )

    config = CampaignConfig.create(
        execution_profile="tuned", implementation_arguments={"vstrt": "", "tas": ""}
    )
    with pytest.raises(CampaignEventError, match="legacy campaigns cannot be resumed"):
        run_campaign(
            campaign_dir,
            config=config,
            resume=True,
            idle_seconds=0,
            run_round=pytest.fail,
            aggregate=pytest.fail,
        )


@pytest.mark.parametrize("field,value", [("writer", "nelux"), ("decode_method", "nvdec")])
def test_aggregate_campaign_rejects_tas_profile_drift_between_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: str
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {"trtvideo": [10.0] * 3, "vstrt": [9.0] * 3, "tas": [8.8] * 3},
    )
    path = campaign_dir / "tas/round-02/run-01/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["parameters"][field] = value
    _write_json(path, manifest)

    with pytest.raises(CampaignError, match="TAS upstream-default"):
        aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)


def test_aggregate_campaign_rejects_tas_graph_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {"trtvideo": [10.0] * 3, "vstrt": [9.0] * 3, "tas": [8.8] * 3},
    )
    path = campaign_dir / "tas/round-01/run-01/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["parameters"]["cuda_graph"] = False
    _write_json(path, manifest)

    with pytest.raises(CampaignError, match="TAS requires cuda_graph=true"):
        aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)


@pytest.mark.parametrize("implementation", ["tas", "vstrt"])
def test_aggregate_campaign_requires_shared_onnx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, implementation: str
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {"trtvideo": [10.0] * 3, "vstrt": [9.0] * 3, "tas": [8.8] * 3},
    )
    path = campaign_dir / f"{implementation}/round-01/run-01/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["assets"]["onnx"]["sha256"] = "another-onnx"
    if implementation == "tas":
        add_tas_evidence(manifest)
    _write_json(path, manifest)

    with pytest.raises(CampaignError, match="ONNX SHA256"):
        aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)


def test_aggregate_campaign_requires_shared_trtvideo_vstrt_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {"trtvideo": [10.0] * 3, "vstrt": [9.0] * 3, "tas": [8.8] * 3},
    )
    for path in campaign_dir.glob("vstrt/round-*/run-01/manifest.json"):
        manifest = json.loads(path.read_text())
        manifest["assets"]["engine"]["sha256"] = "rebuilt-engine"
        _write_json(path, manifest)

    with pytest.raises(CampaignError, match="must use the same serialized engine"):
        aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10)


@pytest.mark.parametrize("replacement", ["VSGAN-tensorrt-docker", "vs-mlrt"])
def test_product_output_rejects_legacy_or_duplicate_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement: str
) -> None:
    monkeypatch.delenv("TRTVIDEO_BUILD_REVISION", raising=False)
    campaign_dir = _campaign(
        tmp_path,
        {"trtvideo": [10.0] * 3, "vstrt": [9.0] * 3, "tas": [8.8] * 3},
    )
    path = _product_output_report(tmp_path)
    report = json.loads(path.read_text())
    report["comparisons"][1]["implementation"] = replacement
    _write_json(path, report)

    with pytest.raises(CampaignError, match="comparison set changed"):
        aggregate_campaign(campaign_dir, root=tmp_path, idle_seconds=10, product_output_report=path)
