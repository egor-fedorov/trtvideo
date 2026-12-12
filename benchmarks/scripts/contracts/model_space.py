"""Identity validation for tensor-space quality evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from benchmarks.scripts.contracts.manifest import ManifestContractError
from benchmarks.scripts.contracts.numbers import is_integer
from benchmarks.scripts.quality.model_space import (
    ModelSpaceError,
    TensorThresholds,
    evaluate_metrics,
)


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


def validate_inference_report(
    report: dict[str, Any],
    *,
    expectation: TensorReportExpectation,
) -> dict[str, dict[str, Any]]:
    """Validate mandatory shared-input TensorRT parity evidence."""
    comparisons = _validate_report(
        report,
        expectation=expectation,
        document_type="inference-parity",
        status="valid",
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
        for comparison in comparisons.values():
            _validate_tensors(comparison, expectation, thresholds)
    except ModelSpaceError as exc:
        raise ManifestContractError(str(exc)) from exc
    return comparisons


def _validate_tensors(
    comparison: dict[str, Any],
    expectation: TensorReportExpectation,
    thresholds: TensorThresholds | None,
) -> None:
    stages = ("input", "output") if thresholds else ("input",)
    remaining = {(stage, index) for stage in stages for index in expectation.frame_indices}
    tensors = comparison.get("tensors")
    if comparison.get("errors") or not isinstance(tensors, list) or len(tensors) != len(remaining):
        raise ManifestContractError("Incomplete tensor evidence")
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
        if tensor.get("status") != "valid" or tensor.get("errors") != []:
            raise ManifestContractError(f"Invalid {stage} tensor status")
        if stage == "input" and (
            metrics.get("sha256_equal") is not True or metrics.get("exact") is not True
        ):
            raise ManifestContractError("Canonical input tensor differs")
        errors = evaluate_metrics(metrics, thresholds)
        if errors:
            raise ManifestContractError(f"Invalid {stage} frame {index}: {', '.join(errors)}")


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
        "publishable": (report.get("publishable"), True),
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
            "status": (comparison.get("status"), status),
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
