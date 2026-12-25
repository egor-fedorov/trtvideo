"""Identity validation for tensor-space quality evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.scripts.campaign.core import IMPLEMENTATIONS
from benchmarks.scripts.contracts.manifest import ManifestContractError
from benchmarks.scripts.contracts.numbers import is_integer
from benchmarks.scripts.quality.model_space import (
    CaptureManifest,
    ModelSpaceError,
    TensorArtifact,
    TensorThresholds,
    evaluate_metrics,
    output_matches_digests,
)
from benchmarks.scripts.runtime.io import read_verified_json
from benchmarks.scripts.tuning.evidence import EvidencePaths


@dataclass(frozen=True)
class TensorComparisonExpectation:
    """Expected identity of one external tensor capture."""

    implementation: str
    engine_sha256: str
    image_id: str
    repository_revision: str
    execution_profile: dict[str, Any]


@dataclass(frozen=True)
class TensorReportExpectation:
    """Expected shared identity of a tensor-space report."""

    workload_id: str
    variant: str
    contract_version: int
    input_sha256: str
    onnx_sha256: str
    comparisons: tuple[TensorComparisonExpectation, ...]
    frame_indices: list[int]
    tensor_shapes: dict[str, list[int]]
    output_thresholds: dict[str, float]
    execution_profile: str | None = None
    reference_engine_sha256: str | None = None
    reference_image_id: str | None = None
    reference_revision: str | None = None
    reference_source_dirty: str | None = None
    reference_execution_profile: dict[str, Any] | None = None


def _check_capture(
    source: EvidencePaths,
    path: Path,
    *,
    entry: dict[str, Any],
    contract: dict[str, Any],
    scope: str,
    canonical_input: str | None,
) -> dict[tuple[str, int], TensorArtifact]:
    """Bind the scored report to the recorded captures without reading tensor binaries."""
    snapshot = read_verified_json(
        source.resolve(source.canonical(path)),
        sha256=entry.get("capture_manifest_sha256"),
        label=f"Tensor {entry['implementation']} capture",
        error=ManifestContractError,
    )
    try:
        capture = CaptureManifest.from_dict(snapshot, path=path)
    except ModelSpaceError as exc:
        raise ManifestContractError(str(exc)) from exc
    if (
        capture.implementation != entry["implementation"]
        or capture.capture_scope != scope
        or capture.workload_id != contract["workload_id"]
        or capture.variant != contract["variant"]
        or capture.execution_profile != entry["execution_profile"]
        or capture.image != entry["image"]
        or capture.input_sha256 != contract["input_sha256"]
        or capture.onnx_sha256 != contract["onnx_sha256"]
        or capture.engine_sha256 != entry["engine_sha256"]
        or capture.canonical_input_manifest_sha256 != canonical_input
    ):
        raise ManifestContractError(f"Tensor capture identity changed: {path}")
    for item in capture.artifacts:
        if list(item.shape) != contract["tensor_shapes"][item.stage]:
            raise ManifestContractError(f"Tensor capture shape changed: {path}")
    if (
        sorted({item.frame_index for item in capture.artifacts})
        != contract["model_space_frame_indices"]
    ):
        raise ManifestContractError(f"Tensor capture frame indices changed: {path}")
    return capture.artifact_map()


def verify_tensor_captures(
    source: EvidencePaths,
    directory: Path,
    *,
    report: dict[str, Any],
    contract: dict[str, Any],
    controls: Path | None = None,
) -> None:
    """Verify per-frame input identity and output comparisons without the raw tensors."""
    reference = report["reference"]
    if reference.get("implementation") != "trtvideo":
        raise ManifestContractError("Tensor reference implementation changed")
    entries = {row["implementation"]: row for row in report["comparisons"]}
    entries["trtvideo"] = reference
    inference = report["document_type"] == "inference-parity"
    captures = {}
    for key, name in IMPLEMENTATIONS.items():
        base = directory if key == "tas" else controls or directory
        shared = inference and key != "trtvideo"
        scope = "shared-input-inference" if shared else "production-preprocessing"
        captures[key] = _check_capture(
            source,
            base / ("inference" if shared else "production") / key / "manifest.json",
            entry=entries[name],
            contract=contract,
            scope="production-reference" if key == "trtvideo" else scope,
            canonical_input=reference["capture_manifest_sha256"] if shared else None,
        )
    if not inference:
        return
    for key, name in IMPLEMENTATIONS.items():
        if key == "trtvideo":
            continue
        for tensor in entries[name]["tensors"]:
            index = tensor["stage"], tensor["frame_index"]
            ref, other = captures["trtvideo"][index], captures[key][index]
            if tensor["stage"] == "input":
                if ref.sha256 != other.sha256:
                    raise ManifestContractError("Shared canonical input tensor differs")
            elif not output_matches_digests(tensor["metrics"], ref, other):
                raise ManifestContractError(
                    f"{name} output frame {other.frame_index} metrics contradict capture digests"
                )


def validate_inference_report(
    report: dict[str, Any],
    *,
    expectation: TensorReportExpectation,
    rejected: bool = False,
) -> dict[str, dict[str, Any]]:
    """Validate mandatory shared-input TensorRT parity evidence."""
    comparisons = _validate_report(
        report,
        expectation=expectation,
        document_type="inference-parity",
        status="invalid" if rejected else "valid",
        acceptance_gate=True,
        label="Inference parity",
    )
    reference_hash = report.get("reference", {}).get("capture_manifest_sha256")
    if report.get("assets", {}).get("canonical_input_manifest_sha256") != reference_hash:
        raise ManifestContractError("Inference parity canonical input source changed")
    for implementation, comparison in comparisons.items():
        if comparison.get("canonical_input_manifest_sha256") != reference_hash:
            raise ManifestContractError(
                f"Inference parity {implementation} canonical input source changed"
            )
    try:
        thresholds = TensorThresholds.from_dict(expectation.output_thresholds, stage="output")
        if report.get("thresholds") != {"output": thresholds.as_dict()}:
            raise ManifestContractError("Inference thresholds changed")
        errors: list[str] = []
        for implementation, comparison in comparisons.items():
            failures = _validate_tensors(comparison, expectation, thresholds)
            if failures and not rejected:
                raise ManifestContractError(f"Invalid {implementation} tensor: {failures}")
            if comparison.get("errors", []) != failures or comparison.get("status") != (
                "invalid" if failures else "valid"
            ):
                raise ManifestContractError("Inference comparison contradicts tensor metrics")
            errors.extend(f"{implementation}: {error}" for error in failures)
        if bool(errors) != rejected or report.get("errors", []) != errors:
            raise ManifestContractError("Inference report contradicts tensor metrics")
    except ModelSpaceError as exc:
        raise ManifestContractError(str(exc)) from exc
    return comparisons


def _validate_tensors(
    comparison: dict[str, Any],
    expectation: TensorReportExpectation,
    thresholds: TensorThresholds | None,
) -> list[str]:
    stages = ("input", "output") if thresholds else ("input",)
    remaining = {(stage, index) for stage in stages for index in expectation.frame_indices}
    tensors = comparison.get("tensors")
    if not isinstance(tensors, list) or len(tensors) != len(remaining):
        raise ManifestContractError("Incomplete tensor evidence")
    failures: list[str] = []
    for tensor in tensors:
        if not isinstance(tensor, dict):
            raise ManifestContractError("Invalid tensor record")
        stage, index = tensor.get("stage"), tensor.get("frame_index")
        if not isinstance(stage, str) or not is_integer(index) or (stage, index) not in remaining:
            raise ManifestContractError("Unexpected or duplicate tensor")
        remaining.remove((stage, index))
        metrics = tensor.get("metrics")
        shape = expectation.tensor_shapes[stage]
        if (
            tensor.get("shape") != shape
            or not isinstance(metrics, dict)
            or not is_integer(metrics.get("elements"))
            or metrics["elements"] != math.prod(shape)
        ):
            raise ManifestContractError(
                f"Incorrect tensor shape or volume for {stage} frame {index}"
            )
        if thresholds is None:
            continue  # Preprocessing is diagnostic, not an acceptance threshold.
        if stage == "input" and (
            metrics.get("sha256_equal") is not True or metrics.get("exact") is not True
        ):
            raise ManifestContractError("Canonical input tensor differs")
        errors = evaluate_metrics(metrics, thresholds)
        if stage == "input" and errors:
            raise ManifestContractError(f"Invalid {stage} frame {index}: {', '.join(errors)}")
        if tensor.get("errors") != errors or tensor.get("status") != (
            "invalid" if errors else "valid"
        ):
            raise ManifestContractError(
                f"Invalid {stage} frame {index}: status or errors contradict metrics: {errors}"
            )
        failures.extend(f"{stage} frame {index}: {error}" for error in errors)
    return failures


def validate_preprocessing_report(
    report: dict[str, Any],
    *,
    expectation: TensorReportExpectation,
) -> dict[str, dict[str, Any]]:
    """Validate identity and completeness of non-gating preprocessing evidence."""
    comparisons = _validate_report(
        report,
        expectation=expectation,
        document_type="preprocessing-diagnostic",
        status="complete",
        acceptance_gate=False,
        label="Preprocessing diagnostic",
    )
    for comparison in comparisons.values():
        if comparison.get("errors"):
            raise ManifestContractError("Incomplete tensor evidence")
        _validate_tensors(comparison, expectation, None)
    return comparisons


def _validate_report(
    report: dict[str, Any],
    *,
    expectation: TensorReportExpectation,
    document_type: str,
    status: str,
    acceptance_gate: bool,
    label: str,
) -> dict[str, dict[str, Any]]:
    checks = {
        "document type": (report.get("document_type"), document_type),
        "status": (report.get("status"), status),
        "publishable": (report.get("publishable"), status != "invalid"),
        "acceptance role": (report.get("acceptance_gate"), acceptance_gate),
        "contract version": (report.get("contract_version"), expectation.contract_version),
        "workload": (report.get("workload_id"), expectation.workload_id),
        "variant": (report.get("variant"), expectation.variant),
        "input SHA256": (
            report.get("assets", {}).get("input_sha256"),
            expectation.input_sha256,
        ),
        "ONNX SHA256": (
            report.get("assets", {}).get("onnx_sha256"),
            expectation.onnx_sha256,
        ),
        "execution profile": (
            report.get("execution_profile"),
            expectation.execution_profile,
        ),
        "frame indices": (report.get("frame_indices"), expectation.frame_indices),
        "reference engine": (
            report.get("reference", {}).get("engine_sha256"),
            expectation.reference_engine_sha256,
        ),
        "reference image": (
            report.get("reference", {}).get("image", {}).get("id"),
            expectation.reference_image_id,
        ),
        "reference revision": (
            report.get("reference", {}).get("image", {}).get("repository_revision"),
            expectation.reference_revision,
        ),
        "reference source state": (
            str(report.get("reference", {}).get("image", {}).get("source_dirty")),
            expectation.reference_source_dirty,
        ),
        "reference execution profile": (
            report.get("reference", {}).get("execution_profile"),
            expectation.reference_execution_profile,
        ),
    }
    for check_label, (actual, expected) in checks.items():
        if expected is not None and actual != expected:
            raise ManifestContractError(f"{label} report changed {check_label}")
    _validate_capture_hash(report.get("reference"), label=f"{label} reference")

    comparisons = report.get("comparisons")
    if not isinstance(comparisons, list):
        raise ManifestContractError(f"{label} report has no comparisons")
    by_implementation: dict[str, dict[str, Any]] = {}
    for comparison in comparisons:
        if not isinstance(comparison, dict):
            continue
        implementation = comparison.get("implementation")
        if isinstance(implementation, str):
            by_implementation[implementation] = comparison
    expected_names = {candidate.implementation for candidate in expectation.comparisons}
    if set(by_implementation) != expected_names or len(comparisons) != len(expected_names):
        raise ManifestContractError(f"{label} report comparison set changed")
    for candidate in expectation.comparisons:
        comparison = by_implementation[candidate.implementation]
        candidate_checks = {
            "engine": (comparison.get("engine_sha256"), candidate.engine_sha256),
            "execution profile": (
                comparison.get("execution_profile"),
                candidate.execution_profile,
            ),
            "image": (comparison.get("image", {}).get("id"), candidate.image_id),
            "revision": (
                comparison.get("image", {}).get("repository_revision"),
                candidate.repository_revision,
            ),
            "source state": (
                str(comparison.get("image", {}).get("source_dirty")),
                "0",
            ),
        }
        # A rejected inference report can contain a mix of successful and failed comparisons.
        if status != "invalid":
            candidate_checks["status"] = (comparison.get("status"), status)
        for check_label, (actual, expected) in candidate_checks.items():
            if actual != expected:
                raise ManifestContractError(
                    f"{label} report changed {candidate.implementation} {check_label}"
                )
        _validate_capture_hash(
            comparison,
            label=f"{label} {candidate.implementation}",
        )
    return by_implementation


def _validate_capture_hash(value: Any, *, label: str) -> None:
    checksum = value.get("capture_manifest_sha256") if isinstance(value, dict) else None
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise ManifestContractError(f"{label} has no valid capture manifest SHA256")
