"""Machine-verifiable resource-limit evidence for adaptive tuning."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.scripts.contracts.benchmark import INCOMPLETE_MP4
from benchmarks.scripts.contracts.manifest import (
    ManifestContractError,
    artifact_path,
    execution_profile,
    load_json,
)
from benchmarks.scripts.contracts.numbers import is_finite_number
from benchmarks.scripts.runtime.nvml import BOUNDARY_ONLY_ERRORS
from benchmarks.scripts.tuning.contract import Candidate, MeasurementPolicy, TunedCandidate

_CUDA_OOM_MARKERS = (
    "Error Code 2: OutOfMemory",
    "CUDA_ERROR_OUT_OF_MEMORY",
    "cudaErrorMemoryAllocation",
    "torch.OutOfMemoryError: CUDA out of memory",
    "torch.cuda.OutOfMemoryError: CUDA out of memory",
)


class ResourceLimitError(RuntimeError):
    """Raised when resource-limit evidence differs from its search contract."""


@dataclass(frozen=True)
class ResourceLimitEvidence:
    """One failed run that proves a candidate exceeded available GPU memory."""

    kind: str
    suite_path: str
    run_manifest_path: str
    stderr_path: str
    stderr_sha256: str

    def as_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "suite": self.suite_path,
            "run_manifest": self.run_manifest_path,
            "stderr": self.stderr_path,
            "stderr_sha256": self.stderr_sha256,
        }


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _contains_cuda_oom(stderr: str) -> bool:
    normalized = stderr.casefold()
    return any(marker.casefold() in normalized for marker in _CUDA_OOM_MARKERS) or (
        "cudamalloc" in normalized and "out of memory" in normalized
    )


def _only_missed_sampling_tick(
    measured: dict[str, Any], manifest: dict[str, Any], interval_ms: object, output_path: str
) -> bool:
    metrics = measured.get("metrics", {})
    nvml = metrics.get("nvml", {})
    wall = metrics.get("wall_time_sec")
    # Never waive a benchmark failure other than the consequences of early exit.
    expected_errors = {
        *BOUNDARY_ONLY_ERRORS,
        f"Measured process exited with code {measured.get('returncode')}",
        "Measured output was not created",
    }
    validation = measured.get("validation")
    output = measured.get("output")
    if (
        isinstance(validation, dict)
        and validation.get("valid") is False
        and validation.get("errors") == [INCOMPLETE_MP4]
        and isinstance(output, dict)
        and output.get("kind") == "output"
        and output.get("path") == output_path
    ):
        expected_errors.add(INCOMPLETE_MP4)
    return (
        nvml.get("valid") is False
        and nvml.get("clean_boundaries_only") is True
        and set(nvml.get("errors", [])) == BOUNDARY_ONLY_ERRORS
        and is_finite_number(wall)
        and is_finite_number(interval_ms)
        and 0 < wall * 1000 < interval_ms
        and manifest.get("status") == "invalid"
        and not manifest.get("reproducibility", {}).get("errors")
        and all(
            err in expected_errors or err.startswith("Lifecycle timing:")
            for err in manifest.get("errors", [])
        )
    )


def detect_cuda_oom(
    *,
    root: Path,
    suite_path: Path,
) -> ResourceLimitEvidence | None:
    """Return hashed CUDA OOM evidence from an invalid benchmark suite."""
    resolved_root = root.resolve()
    resolved_suite = suite_path.resolve()
    suite = load_json(resolved_suite)
    if suite.get("status") != "invalid" or suite.get("errors"):
        return None
    runs = suite.get("runs")
    if not isinstance(runs, list):
        return None
    evidence = None
    for index, run in enumerate(runs, 1):
        if not isinstance(run, dict):
            return None
        manifest_path = artifact_path(
            resolved_root,
            run.get("manifest"),
            label="resource-limit run manifest",
        )
        if manifest_path != resolved_suite.parent / f"run-{index:02d}/manifest.json":
            return None
        manifest = load_json(manifest_path)
        errors = manifest.get("errors", [])
        if any("throttle" in str(err).lower() or "thermal" in str(err).lower() for err in errors):
            return None
        measured = manifest.get("measured") or {}
        if measured and measured.get("metrics", {}).get("nvml", {}).get("valid") is not True:
            interval = suite.get("parameters", {}).get("nvml_sample_interval_ms")
            output_path = (
                manifest_path.with_name("output.mp4").relative_to(resolved_root).as_posix()
            )
            if not _only_missed_sampling_tick(measured, manifest, interval, output_path):
                return None
        if manifest.get("status") == "valid":
            continue
        if manifest.get("status") != "invalid" or evidence is not None:
            return None
        artifact_name = "measured_stderr" if measured else "warmup_stderr"
        if measured and (
            type(measured.get("returncode")) is not int or measured["returncode"] == 0
        ):
            return None
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, dict):
            return None
        value = artifacts.get(artifact_name)
        if not isinstance(value, str):
            return None
        stderr_path = artifact_path(resolved_root, value, label=f"resource-limit {artifact_name}")
        expected_name = "measured.stderr.log" if measured else "warmup.stderr.log"
        if stderr_path != manifest_path.parent / expected_name or not stderr_path.is_file():
            return None
        stderr = stderr_path.read_bytes()
        if not _contains_cuda_oom(stderr.decode("utf-8", errors="replace")):
            return None
        evidence = ResourceLimitEvidence(
            kind="cuda-out-of-memory",
            suite_path=_relative(resolved_suite, resolved_root),
            run_manifest_path=_relative(manifest_path, resolved_root),
            stderr_path=_relative(stderr_path, resolved_root),
            stderr_sha256=hashlib.sha256(stderr).hexdigest(),
        )
    return evidence


def validate_cuda_oom_record(
    record: dict[str, Any],
    *,
    candidate: Candidate,
    policy: MeasurementPolicy,
    workload_id: str,
    variant: str,
    contract_version: int,
    root: Path,
    suite_path: Path,
) -> None:
    """Revalidate a persisted resource-ceiling record from raw artifacts."""
    try:
        suite = load_json(suite_path)
        parameters = suite.get("parameters")
        if not isinstance(parameters, dict):
            raise ResourceLimitError("Resource-limit suite has no parameters")
        expected_suite = {
            "status": "invalid",
            "workload_id": workload_id,
            "benchmark_contract_version": contract_version,
            "variant": variant,
        }
        changed = [key for key, value in expected_suite.items() if suite.get(key) != value]
        expected_parameters = {
            **candidate.execution_profile(),
            "frames": policy.measured_frames,
            "warmup_frames": policy.warmup_frames,
            "initial_runs": policy.initial_runs,
            "extra_runs_on_spread": policy.extra_runs_on_spread,
            "spread_threshold": policy.spread_threshold,
            "max_relative_spread": policy.max_relative_spread,
            "idle_seconds": policy.idle_seconds,
            "bitrate_validation": policy.bitrate_validation,
        }
        changed.extend(
            key for key, value in expected_parameters.items() if parameters.get(key) != value
        )
        if execution_profile(parameters) != candidate.execution_profile():
            changed.append("execution_profile")
        if changed:
            raise ResourceLimitError(
                "Resource-limit contract changed: " + ", ".join(sorted(set(changed)))
            )
        detected = detect_cuda_oom(root=root, suite_path=suite_path)
    except (ManifestContractError, OSError) as exc:
        raise ResourceLimitError(f"Invalid resource-limit artifact: {exc}") from exc
    expected_record = (
        {
            "candidate_id": candidate.candidate_id,
            **(
                {"num_streams": candidate.num_streams}
                if isinstance(candidate, TunedCandidate)
                else {"execution_profile": candidate.execution_profile()}
            ),
            **detected.as_dict(),
        }
        if detected is not None
        else None
    )
    if record != expected_record:
        raise ResourceLimitError("Resource-limit evidence changed")
