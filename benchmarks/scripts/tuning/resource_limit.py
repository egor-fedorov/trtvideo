"""Machine-verifiable resource-limit evidence for adaptive tuning."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.scripts.contracts.benchmark import INCOMPLETE_MP4
from benchmarks.scripts.contracts.manifest import (
    ManifestContractError,
    execution_profile,
    load_json,
)
from benchmarks.scripts.contracts.numbers import is_finite_number
from benchmarks.scripts.runtime.nvml import valid_sampling_window
from benchmarks.scripts.tuning.contract import Candidate, MeasurementPolicy, TunedCandidate
from benchmarks.scripts.tuning.evidence import EvidencePaths, RepositoryEvidence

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


def _contains_cuda_oom(stderr: str) -> bool:
    normalized = stderr.casefold()
    return any(marker.casefold() in normalized for marker in _CUDA_OOM_MARKERS) or (
        "cudamalloc" in normalized and "out of memory" in normalized
    )


def _isolated_failure(
    manifest: dict[str, Any], stage: str, interval_ms: object, output_path: str
) -> bool:
    failed = manifest.get(stage)
    if not isinstance(failed, dict) or failed.get("timeout_seconds") is not None:
        return False
    code = failed.get("returncode")
    if type(code) is not int or code <= 0 or code == 124:
        return False
    if manifest.get("reproducibility", {}).get("errors"):
        return False
    if stage == "measured":
        warmup = manifest.get("warmup", {})
        if warmup.get("returncode") != 0 or warmup.get("validation", {}).get("valid") is not True:
            return False
    metrics = failed.get("metrics")
    if not isinstance(metrics, dict):
        return False
    wall = metrics.get("wall_time_sec")
    nvml = metrics.get("nvml")
    if not is_finite_number(wall) or wall <= 0 or not isinstance(nvml, dict):
        return False
    if not valid_sampling_window(nvml, interval_ms, oom_wall_sec=wall):
        return False
    label = stage.capitalize()
    expected = {f"{label} process exited with code {code}", *nvml["errors"]}
    validation = failed.get("validation")
    output = failed.get("output")
    missing = f"{label} output was not created"
    if not isinstance(validation, dict) or validation.get("valid") is not False:
        return False
    if validation.get("errors") == [missing] and output is None:
        expected.add(missing)
    elif (
        validation.get("errors") == [INCOMPLETE_MP4]
        and isinstance(output, dict)
        and output.get("kind") == "output"
        and output.get("path") == output_path
    ):
        expected.add(INCOMPLETE_MP4)
    else:
        return False
    errors = manifest.get("errors")
    if not isinstance(errors, list) or not all(isinstance(e, str) for e in errors):
        return False
    return {
        e for e in errors if not (stage == "measured" and e.startswith("Lifecycle timing:"))
    } == expected


def detect_cuda_oom(
    *,
    root: Path,
    suite_path: Path,
) -> ResourceLimitEvidence | None:
    """Return hashed CUDA OOM evidence from an invalid benchmark suite."""
    resolved = suite_path.resolve()
    return _detect_cuda_oom(RepositoryEvidence(root), resolved, load_json(resolved))


def _detect_cuda_oom(
    source: EvidencePaths, resolved_suite: Path, suite: dict[str, Any]
) -> ResourceLimitEvidence | None:
    if suite.get("status") != "invalid" or suite.get("errors"):
        return None
    runs = suite.get("runs")
    if not isinstance(runs, list):
        return None
    interval = suite.get("parameters", {}).get("nvml_sample_interval_ms")
    evidence = None
    for index, run in enumerate(runs, 1):
        if not isinstance(run, dict):
            return None
        manifest_path = source.resolve(run.get("manifest", ""))
        if manifest_path != resolved_suite.parent / f"run-{index:02d}/manifest.json":
            return None
        manifest = load_json(manifest_path)
        if manifest.get("status") == "valid":
            nvml = manifest.get("measured", {}).get("metrics", {}).get("nvml")
            if (
                manifest.get("errors")
                or manifest.get("reproducibility", {}).get("publishable") is not True
                or not valid_sampling_window(nvml, interval)
            ):
                return None
            continue
        if manifest.get("status") != "invalid" or evidence is not None:
            return None
        stage = "measured" if "measured" in manifest else "warmup"
        output_name = "output.mp4" if stage == "measured" else "warmup.mp4"
        if not _isolated_failure(
            manifest,
            stage,
            interval,
            source.canonical(manifest_path.with_name(output_name)),
        ):
            return None
        artifact_name = f"{stage}_stderr"
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, dict):
            return None
        value = artifacts.get(artifact_name)
        if not isinstance(value, str):
            return None
        stderr_path = source.resolve(value)
        expected_name = f"{stage}.stderr.log"
        if stderr_path != manifest_path.parent / expected_name or not stderr_path.is_file():
            return None
        stderr = stderr_path.read_bytes()
        if not _contains_cuda_oom(stderr.decode("utf-8", errors="replace")):
            return None
        evidence = ResourceLimitEvidence(
            kind="cuda-out-of-memory",
            suite_path=source.canonical(resolved_suite),
            run_manifest_path=source.canonical(manifest_path),
            stderr_path=source.canonical(stderr_path),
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
    source: EvidencePaths,
    suite_path: Path,
) -> None:
    """Revalidate a persisted resource-ceiling record from raw artifacts."""
    try:
        if source.resolve(record.get("suite", "")) != suite_path:
            raise ResourceLimitError("Resource-limit evidence changed")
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
        expected_parameters = {**candidate.execution_profile(), **policy.suite_parameters()}
        changed.extend(
            key for key, value in expected_parameters.items() if parameters.get(key) != value
        )
        if execution_profile(parameters) != candidate.execution_profile():
            changed.append("execution_profile")
        if changed:
            raise ResourceLimitError(
                "Resource-limit contract changed: " + ", ".join(sorted(set(changed)))
            )
        detected = _detect_cuda_oom(source, suite_path, suite)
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
