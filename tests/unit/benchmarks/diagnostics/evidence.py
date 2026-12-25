"""Synthetic raw Nsight evidence shared by resume and publication tests."""

from pathlib import Path

from benchmarks.scripts.diagnostics.nsight import NsightPaths
from benchmarks.scripts.runtime.io import sha256_file, write_json
from tests.unit.benchmarks.video_evidence import stage


def shorten_capture(report: dict, *, adjust_timing: bool) -> None:
    report["parameters"]["frames"] = 1
    report["commands"]["profile"][-1] = "1"
    validation = report["profile"]["output_validation"]
    validation["contract"]["frames"] = 1
    observed = validation["observed"]
    observed.update(frame_count=1, packet_count=1, luma_murmur3=observed["luma_murmur3"][:1])
    if adjust_timing:
        observed.update(duration_sec=1 / 24, keyframe_count=1, keyframe_gaps_frames=[])


def write_nsight_capture(root: Path, directory: Path) -> dict:
    paths = NsightPaths.create(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths.trace.write_bytes(b"synthetic trace")
    if not paths.sqlite.exists():
        paths.sqlite.write_bytes(b"synthetic database")
    validation = stage(120)["validation"]
    validation["contract"] = {"frames": 120, "fps": "24/1", "gop_frames": 24}
    report = {
        "document_type": "nsight-diagnostic",
        "scope": "diagnostic",
        "status": "valid",
        "publishable": False,
        "errors": [],
        "workload_id": "liveaction-span-madrid-v1",
        "variant": "1080p",
        "benchmark_contract_version": 2,
        "started_at_utc": "2026-12-15T00:00:00Z",
        "profile": {"returncode": 0, "output_validation": validation},
        "parameters": {"frames": 120},
        "commands": {"profile": ["nsys", "profile", "trtvideo", "--max-frames", "120"]},
        "environment": {
            "image": {"repository_revision": "a" * 40, "source_dirty": False},
            "cpu": {},
            "gpu": {},
            "software": {},
        },
        "limitations": ["synthetic data"],
        "artifacts": {
            "trace": paths.trace.relative_to(root).as_posix(),
            "trace_sha256": sha256_file(paths.trace),
            "sqlite": paths.sqlite.relative_to(root).as_posix(),
            "sqlite_sha256": sha256_file(paths.sqlite),
            "output": paths.video.relative_to(root).as_posix(),
        },
    }
    write_json(paths.manifest, report)
    return report
