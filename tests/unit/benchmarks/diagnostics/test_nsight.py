from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.scripts.diagnostics import nsight
from benchmarks.scripts.diagnostics.nsight import (
    OPTIONAL_EMPTY_STATS_REPORTS,
    STATS_REPORTS,
    TRACE_APIS,
    NsightPaths,
    build_export_command,
    build_nsight_command,
    build_plan,
    build_stats_command,
    build_trtvideo_command,
    gpu_video_preflight_error,
)
from benchmarks.scripts.runtime.io import sha256_file
from tests.unit.benchmarks.video_evidence import stage


def manifest() -> dict:
    return {
        "id": "span-test",
        "clip": {
            "fps": "24/1",
            "variants": [
                {
                    "name": "1080p",
                    "path": "videos/span_1080p.mp4",
                    "benchmark_output": {
                        "width": 3840,
                        "height": 2160,
                        "bitrate_mbps": 60,
                    },
                }
            ],
        },
    }


def args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        manifest=str(tmp_path / "manifest.json"),
        variant="1080p",
        engine="models/span_1080p.engine",
        output_dir=str(tmp_path / "diagnostic"),
        gpu_id=0,
        frames=120,
        nsys="nsys",
        json=None,
        dry_run=False,
    )


def test_trtvideo_command_uses_regular_production_path(tmp_path: Path) -> None:
    command = build_trtvideo_command(
        args(tmp_path),
        manifest(),
        output_path=tmp_path / "output.mp4",
    )

    assert command[:2] == ["trtvideo", "--engine"]
    assert "--backend" not in command
    assert command[command.index("--max-frames") + 1] == "120"
    assert command[command.index("--bitrate-mbps") + 1] == "60"
    assert "--profile" not in command
    assert "--profile-json" not in command
    assert "--cuda-graph" not in command


def test_nsight_command_enables_required_trace_providers(tmp_path: Path) -> None:
    parsed = args(tmp_path)
    paths = NsightPaths.create(Path(parsed.output_dir))

    command = build_nsight_command(parsed, manifest(), paths=paths)

    assert command[:3] == ["nsys", "profile", f"--trace={TRACE_APIS}"]
    assert "--sample=none" in command
    assert "--cpuctxsw=none" in command
    assert "--gpu-video-devices=0" in command
    assert command[command.index("--output") + 1] == str(paths.trace_base)
    assert command[command.index("trtvideo") :] == build_trtvideo_command(
        parsed,
        manifest(),
        output_path=paths.video,
    )


def test_stats_command_reads_preexported_sqlite_quietly(tmp_path: Path) -> None:
    command = build_stats_command(
        "nsys",
        STATS_REPORTS[0],
        tmp_path / "trace.sqlite",
    )

    assert "--quiet" in command
    assert not any(value.startswith("--force-export") for value in command)
    assert command[command.index("--report") + 1] == STATS_REPORTS[0]
    assert command[command.index("--format") + 1] == "csv"
    assert command[-1] == str(tmp_path / "trace.sqlite")


def test_export_command_overwrites_one_sqlite_for_all_reports(tmp_path: Path) -> None:
    paths = NsightPaths.create(tmp_path)

    command = build_export_command("nsys", paths)

    assert command[:3] == ["nsys", "export", "--type=sqlite"]
    assert "--force-overwrite=true" in command
    assert "--quiet=true" in command
    assert command[command.index("--output") + 1] == str(paths.sqlite)
    assert command[-1] == str(paths.trace)


def test_dry_run_plan_is_explicitly_non_publishable(tmp_path: Path) -> None:
    parsed = args(tmp_path)
    Path(parsed.manifest).write_text(
        """{
  "id": "span-test",
  "clip": {
    "variants": [
      {
        "name": "1080p",
        "path": "videos/span_1080p.mp4",
        "benchmark_output": {
          "width": 3840,
          "height": 2160,
          "bitrate_mbps": 60
        }
      }
    ]
  }
}
""",
        encoding="utf-8",
    )

    plan, _ = build_plan(parsed)

    assert plan["implementation"]["role"] == "diagnostic"
    assert plan["parameters"]["frames"] == 120
    assert plan["parameters"]["gpu_video_trace"] is True
    assert plan["parameters"]["cpu_sampling"] is False
    assert plan["parameters"]["cuda_graph"] is False
    assert "Profiler overhead makes trace FPS non-publishable." in plan["limitations"]


def test_gpu_video_preflight_rejects_success_without_gpu() -> None:
    error = gpu_video_preflight_error(
        0,
        ("Could not find any NVIDIA GPUs. GPU video accelerator tracing is not available."),
        gpu_id=0,
    )

    assert error is not None
    assert "GPU 0" in error


def test_gpu_memory_summaries_may_be_empty() -> None:
    assert {
        "cuda_gpu_mem_time_sum",
        "cuda_gpu_mem_size_sum",
    } == OPTIONAL_EMPTY_STATS_REPORTS


@pytest.mark.parametrize(
    "fault", [None, "packet_count", "contract", "luma", "empty_trace", "journal"]
)
def test_capture_pins_only_complete_standalone_evidence(tmp_path, monkeypatch, fault):
    parsed = args(tmp_path)
    paths = NsightPaths.create(Path(parsed.output_dir))
    workload = {**manifest(), "benchmark": {"contract_version": 2}}
    validation = stage(parsed.frames)["validation"]
    validation["contract"] = {
        "frames": 1 if fault == "contract" else parsed.frames,
        "fps": "24/1",
        "gop_frames": 24,
    }
    if fault == "luma":
        validation["observed"]["luma_murmur3"].pop()
    if fault == "packet_count":
        validation["observed"]["packet_count"] -= 1

    def profile(command, *, paths):
        paths.trace.write_bytes(b"" if fault == "empty_trace" else b"trace")
        paths.video.write_bytes(b"mp4")
        return 0

    def run_text(command):
        if command[1] == "export":
            paths.sqlite.write_bytes(b"database")
            if fault == "journal":
                Path(f"{paths.sqlite}-journal").write_bytes(b"pending")
        else:
            assert fault != "journal", "stats must not consume uncommitted changes"
        return 0, "data", ""

    sampler = SimpleNamespace(initialize=lambda: {}, shutdown=lambda: None)
    monkeypatch.setattr(nsight, "validate_config", lambda *_: None)
    monkeypatch.setattr(nsight, "load_engine_contract", lambda *_: ({}, Path("sidecar")))
    monkeypatch.setattr(nsight, "collect_assets", lambda *_: ({}, workload["id"]))
    monkeypatch.setattr(nsight, "NvmlSampler", lambda *_: sampler)
    monkeypatch.setattr(nsight, "collect_environment", lambda *_: {"software": {}})
    monkeypatch.setattr(nsight, "environment_errors", lambda *_: [])
    monkeypatch.setattr(nsight, "_write_preflight", lambda *a, **k: ("test", []))
    monkeypatch.setattr(nsight, "_run_profile", profile)
    monkeypatch.setattr(nsight, "_run_text", run_text)
    monkeypatch.setattr(nsight, "probe_video", lambda *_: None)
    monkeypatch.setattr(nsight, "output_contract", lambda *_: None)
    monkeypatch.setattr(nsight, "validate_output", lambda *_: validation)

    report, code = nsight.run_diagnostic(parsed, workload, root=tmp_path)
    assert json.loads(paths.manifest.read_bytes()) == report
    assert report["publishable"] is False
    if fault is None:
        assert code == 0 and report["status"] == "valid"
        assert report["artifacts"]["trace_sha256"] == sha256_file(paths.trace)
        assert report["artifacts"]["sqlite_sha256"] == sha256_file(paths.sqlite)
    else:
        assert code == 2 and report["status"] == "invalid" and report["errors"]
        if fault == "journal":
            assert Path(f"{paths.sqlite}-journal").read_bytes() == b"pending"


def test_standalone_capture_allows_a_short_trace():
    validation = stage(1)["validation"]
    validation["contract"] = {"frames": 1, "fps": "24/1", "gop_frames": 24}
    assert nsight.capture_frames(1, validation, ["trtvideo", "--max-frames", "1"], fps="24/1") == 1


def test_capture_does_not_replace_an_existing_attempt(tmp_path):
    parsed = args(tmp_path)
    paths = NsightPaths.create(Path(parsed.output_dir))
    paths.output_dir.mkdir()
    paths.trace.write_bytes(b"saved trace")
    paths.manifest.write_bytes(b"saved manifest")
    with pytest.raises(nsight.NsightError, match="not empty"):
        nsight.run_diagnostic(parsed, manifest(), root=tmp_path)
    assert paths.trace.read_bytes() == b"saved trace"
    assert paths.manifest.read_bytes() == b"saved manifest"
