"""Identity shared by the matrix producer and consumer of final quality reports."""

from typing import Any

from benchmarks.scripts.contracts.manifest import ManifestContractError
from benchmarks.scripts.contracts.numbers import is_integer

WINNER_QUALITY_TYPES = {
    "inference_parity": ("inference-parity", "valid", True),
    "preprocessing_diagnostic": ("preprocessing-diagnostic", "complete", False),
    "product_output": ("product-output-parity", "valid", None),
}


def validate_winner_quality(
    name: str, report: dict[str, Any], *, workload_id: str, variant: str, tensor_version: object
) -> None:
    document_type, status, gate = WINNER_QUALITY_TYPES[name]
    if (
        report.get("document_type") != document_type
        or report.get("status") != status
        or report.get("errors") != []
        or report.get("publishable") is not True
        or report.get("workload_id") != workload_id
        or report.get("variant") != variant
    ):
        raise ManifestContractError(f"{name} quality evidence is not publishable")
    if gate is not None:
        if report.get("acceptance_gate") is not gate:
            raise ManifestContractError(f"{name} acceptance role changed")
        version = report.get("contract_version")
        if (
            not is_integer(tensor_version)
            or tensor_version < 1
            or not is_integer(version)
            or version != tensor_version
        ):
            raise ManifestContractError(f"{name} contract version changed")
