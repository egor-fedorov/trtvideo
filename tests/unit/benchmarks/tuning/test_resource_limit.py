from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks.scripts.contracts.benchmark import INCOMPLETE_MP4
from benchmarks.scripts.runtime.nvml import NvmlSample, summarize_samples
from benchmarks.scripts.runtime.validation import OutputContract, validate_output
from benchmarks.scripts.runtime.video_suite import asset_record
from benchmarks.scripts.tuning.resource_limit import detect_cuda_oom
from tests.unit.benchmarks.video_evidence import telemetry


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _invalid_suite(tmp_path: Path, stderr: str) -> tuple[Path, Path]:
    run_dir = tmp_path / "artefacts" / "candidate" / "run-01"
    stderr_path = run_dir / "warmup.stderr.log"
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.write_text(stderr, encoding="utf-8")
    manifest_path = run_dir / "manifest.json"
    _write_json(
        manifest_path,
        {
            "status": "invalid",
            "errors": ["Warmup process exited with code 1", "Warmup output was not created"],
            "warmup": {
                "returncode": 1,
                "validation": {"valid": False, "errors": ["Warmup output was not created"]},
                "metrics": {
                    "wall_time_sec": 1.0,
                    "nvml": telemetry(),
                },
            },
            "artifacts": {
                "warmup_stderr": stderr_path.relative_to(tmp_path).as_posix(),
            },
        },
    )
    suite_path = run_dir.parent / "suite.json"
    _write_json(
        suite_path,
        {
            "status": "invalid",
            "parameters": {"nvml_sample_interval_ms": 100},
            "runs": [
                {
                    "manifest": manifest_path.relative_to(tmp_path).as_posix(),
                }
            ],
        },
    )
    return suite_path, stderr_path


@pytest.mark.parametrize(
    "fault",
    [
        "timeout",
        "timeout-field",
        "color",
        "thermal",
        "accounting",
        "missing",
        "extra-error",
        "successful",
    ],
)
def test_warmup_oom_marker_cannot_mask_another_failure(tmp_path, fault):
    suite_path, log = _invalid_suite(tmp_path, "cudaErrorMemoryAllocation")
    path = log.with_name("manifest.json")
    manifest = json.loads(path.read_text())
    stage = manifest["warmup"]
    if fault == "timeout":
        stage["returncode"] = 124
        manifest["errors"][0] = "Warmup process exited with code 124"
    elif fault == "timeout-field":
        stage["timeout_seconds"] = 120
    elif fault == "color":
        stage["validation"]["errors"] = ["Wrong color range"]
        manifest["errors"][1] = "Wrong color range"
    elif fault == "thermal":
        stage["metrics"]["nvml"]["throttle_reasons"] = ["hw_slowdown"]
    elif fault == "accounting":
        stage["metrics"]["nvml"]["valid"] = False
    elif fault == "missing":
        del stage["metrics"]
    elif fault == "extra-error":
        manifest["errors"].append("Infrastructure failure")
    else:
        stage["returncode"] = 0
    _write_json(path, manifest)
    assert detect_cuda_oom(root=tmp_path, suite_path=suite_path) is None


def test_detect_cuda_oom_returns_hashed_evidence(tmp_path: Path) -> None:
    suite_path, stderr_path = _invalid_suite(
        tmp_path,
        "Error Code 2: OutOfMemory (Requested size was 3450470400 bytes.)\n",
    )

    evidence = detect_cuda_oom(root=tmp_path, suite_path=suite_path)

    assert evidence is not None
    assert evidence.kind == "cuda-out-of-memory"
    assert evidence.suite_path == suite_path.relative_to(tmp_path).as_posix()
    assert evidence.stderr_path == stderr_path.relative_to(tmp_path).as_posix()
    assert evidence.stderr_sha256 == hashlib.sha256(stderr_path.read_bytes()).hexdigest()


def test_detect_cuda_oom_accepts_vstrt_cuda_malloc_failure(tmp_path: Path) -> None:
    suite_path, _ = _invalid_suite(
        tmp_path,
        "operator(): 'cudaMalloc(&d_data.data, size)' failed: out of memory\n",
    )

    evidence = detect_cuda_oom(root=tmp_path, suite_path=suite_path)

    assert evidence is not None
    assert evidence.kind == "cuda-out-of-memory"


def test_detect_cuda_oom_does_not_accept_unrelated_failure(tmp_path: Path) -> None:
    suite_path, _ = _invalid_suite(tmp_path, "Failed to initialize VSScript\n")

    assert detect_cuda_oom(root=tmp_path, suite_path=suite_path) is None


def test_detect_cuda_oom_rejects_generic_out_of_memory(tmp_path: Path) -> None:
    suite_path, _ = _invalid_suite(tmp_path, "Host allocator failed: out of memory\n")

    assert detect_cuda_oom(root=tmp_path, suite_path=suite_path) is None


@pytest.mark.parametrize("exception", ["torch.OutOfMemoryError", "torch.cuda.OutOfMemoryError"])
def test_detect_tas_cuda_out_of_memory(tmp_path, exception) -> None:
    suite_path, _ = _invalid_suite(
        tmp_path, f"{exception}: CUDA out of memory. Tried to allocate 2 GiB"
    )
    assert detect_cuda_oom(root=tmp_path, suite_path=suite_path) is not None


def test_thermal_slowdown_is_not_a_resource_ceiling(tmp_path) -> None:
    suite_path, _ = _invalid_suite(
        tmp_path, "Invalid throttle reasons observed: sw_thermal_slowdown"
    )
    assert detect_cuda_oom(root=tmp_path, suite_path=suite_path) is None


def test_cuda_oom_does_not_hide_concurrent_thermal_failure(tmp_path) -> None:
    suite_path, _ = _invalid_suite(tmp_path, "torch.OutOfMemoryError: CUDA out of memory")
    manifest_path = suite_path.parent / "run-01/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["errors"] = ["Invalid throttle reasons observed: sw_thermal_slowdown"]
    _write_json(manifest_path, manifest)
    assert detect_cuda_oom(root=tmp_path, suite_path=suite_path) is None


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "no-baseline",
        "no-post",
        "thermal",
        "accounting",
        "busy",
        "power-policy",
        "unrelated-stderr",
        "successful-exit",
        "long-window",
        "driver-error",
        "other-manifest-error",
        "other-run",
    ],
)
@pytest.mark.parametrize("output_exists", [False, True])
@pytest.mark.parametrize("stage", ["warmup", "measured"])
def test_cuda_oom_before_first_tick(tmp_path, fault, output_exists, stage):
    signature = "cudaErrorMemoryAllocation"
    suite_path, warmup_log = _invalid_suite(tmp_path, signature)
    run = warmup_log.parent
    log = run / f"{stage}.stderr.log"
    log.write_text("host allocator failed" if fault == "unrelated-stderr" else signature)
    baseline = NvmlSample(
        relative_sec=-0.01,
        power_w=40,
        memory_used_mib=100,
        gpu_utilization_percent=0,
        memory_utilization_percent=0,
        temperature_c=50,
        graphics_clock_mhz=1000,
        memory_clock_mhz=4000,
        power_limit_w=350,
        compute_process_count=0,
        graphics_process_count=0,
        throttle_reasons=(),
    )
    wall = 0.2 if fault == "long-window" else 0.05
    post = replace(baseline, relative_sec=wall + 0.01)
    if fault == "thermal":
        post = replace(post, throttle_reasons=("sw_thermal_slowdown",))
    if fault == "power-policy":
        post = replace(post, power_limit_w=300)
    if fault == "busy":
        baseline = replace(baseline, compute_process_count=1)
    if fault == "accounting":
        post = replace(post, graphics_process_count=None)
    samples = ([baseline] if fault != "no-baseline" else []) + (
        [post] if fault != "no-post" else []
    )
    nvml = summarize_samples(samples, wall_time_sec=wall, frames=300)
    assert not nvml["valid"] and nvml["power"]["energy_j"] is None
    if fault == "driver-error":
        nvml["errors"].append("NVML driver error")
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["artifacts"][f"{stage}_stderr"] = str(log.relative_to(tmp_path))
    if stage == "measured":
        manifest["warmup"] = {"returncode": 0, "validation": {"valid": True, "errors": []}}
    manifest[stage] = {
        "returncode": 0 if fault == "successful-exit" else 1,
        "metrics": {"wall_time_sec": wall, "nvml": nvml},
    }
    media_errors = [f"{stage.capitalize()} output was not created"]
    manifest[stage]["validation"] = {"valid": False, "errors": media_errors}
    if output_exists:
        output = run / ("warmup.mp4" if stage == "warmup" else "output.mp4")
        output.touch()
        validation = validate_output(output, OutputContract(1280, 720, "24", 300))
        assert not validation["valid"] and validation["errors"] == [INCOMPLETE_MP4]
        manifest[stage]["validation"] = validation
        manifest[stage]["output"] = asset_record("output", output, tmp_path)
        media_errors = validation["errors"]
    manifest["errors"] = [
        f"{stage.capitalize()} process exited with code 1",
        *media_errors,
        *nvml["errors"],
    ]
    if fault == "other-manifest-error":
        manifest["errors"].append("Other infrastructure failure")
    _write_json(run / "manifest.json", manifest)
    suite = json.loads(suite_path.read_text())
    if fault == "other-run":
        other = run.parent / "run-02/manifest.json"
        _write_json(other, {"status": "invalid", "errors": ["NVML failed"]})
        suite["runs"].append({"manifest": str(other.relative_to(tmp_path))})
    _write_json(suite_path, suite)
    evidence = detect_cuda_oom(root=tmp_path, suite_path=suite_path)
    if fault is None:
        assert evidence is not None
        assert evidence.stderr_path == str(log.relative_to(tmp_path))
        assert evidence.stderr_sha256 == hashlib.sha256(log.read_bytes()).hexdigest()
        if output_exists:
            manifest[stage]["output"]["path"] = "run-02/output.mp4"
            _write_json(run / "manifest.json", manifest)
            assert detect_cuda_oom(root=tmp_path, suite_path=suite_path) is None
    else:
        assert evidence is None
