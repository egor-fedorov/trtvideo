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
    name: str,
    report: dict[str, Any],
    *,
    workload_id: str,
    variant: str,
    tensor_version: object,
    sdr_conversion: object,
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
        reference = report.get("reference")
        profile = reference.get("execution_profile") if isinstance(reference, dict) else None
        if (
            not isinstance(sdr_conversion, dict)
            or not isinstance(profile, dict)
            or profile.get("sdr_conversion") != sdr_conversion
        ):
            raise ManifestContractError(f"{name} changed SDR conversion")


def validate_selection(
    selection: dict[str, Any],
    state: dict[str, Any],
    campaign: dict[str, Any],
    *,
    winners: dict[str, Any],
    quality: dict[str, Any],
) -> None:
    """Bind the ranked winners, verified quality and actual campaign profiles."""
    if (
        selection.get("status") != "valid"
        or state.get("status") != "complete"
        or any(
            item.get(key) != campaign.get(key)
            for item in (selection, state)
            for key in ("workload_id", "variant", "benchmark_contract_version")
        )
    ):
        raise ManifestContractError("Selection or search state differs from campaign")
    if selection.get("winners") != winners or set(winners) != {"vstrt", "tas"}:
        raise ManifestContractError("Selected winners differ from campaign evidence")
    profiles = campaign.get("parameters", {}).get("execution_profiles", {})
    for name, winner in winners.items():
        profile = winner.get("execution_profile") if isinstance(winner, dict) else None
        if not isinstance(profile, dict) or not profile or profile != profiles.get(name):
            raise ManifestContractError(f"{name} winner execution profile differs from campaign")
        matches = [
            c
            for c in selection["candidates"]
            if c.get("implementation") == name
            and c.get("candidate_id") == winner.get("candidate_id")
        ]
        if (
            len(matches) != 1
            or matches[0].get("status") != "eligible"
            or any(matches[0].get(key) != value for key, value in winner.items())
        ):
            raise ManifestContractError(f"{name} winner differs from confirmed candidate")
    for kind in WINNER_QUALITY_TYPES:
        checked = campaign.get("quality", {}).get(kind, {})
        if quality.get(kind) != {"path": checked.get("report"), "sha256": checked.get("sha256")}:
            raise ManifestContractError(f"{kind} differs from aggregated quality evidence")
