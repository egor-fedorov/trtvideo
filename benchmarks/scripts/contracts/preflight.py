"""Replay TAS eligibility and exclusions from JSON evidence in a copied tuning session."""

from pathlib import Path
from typing import Any

from benchmarks.scripts.campaign.core import IMPLEMENTATIONS
from benchmarks.scripts.contracts.manifest import (
    ManifestContractError,
    RunExpectation,
    RunIdentity,
    extract_run_identity,
    sdr_conversion,
    validate_run_manifest,
)
from benchmarks.scripts.contracts.model_space import (
    validate_inference_report,
    verify_tensor_captures,
)
from benchmarks.scripts.contracts.winner_quality import (
    tensor_report_expectation,
    validate_product_comparisons,
    validate_winner_quality,
)
from benchmarks.scripts.quality.preflight_tas import VSTRT_PROFILE
from benchmarks.scripts.runtime.io import read_verified_json
from benchmarks.scripts.tuning.evidence import EvidencePaths


def _product_identity(
    source: EvidencePaths,
    path: Path,
    *,
    entry: dict[str, Any],
    implementation: str,
    contract: dict[str, Any],
    first: dict[str, Any],
    shared_controls: bool,
) -> RunIdentity:
    if source.resolve(entry.get("run_manifest", "")) != path:
        raise ManifestContractError(f"Preflight product-output references another run: {path}")
    run = read_verified_json(
        path,
        sha256=entry.get("run_manifest_sha256"),
        label=f"Preflight {implementation} run",
        error=ManifestContractError,
    )
    identity = validate_run_manifest(
        run,
        expectation=RunExpectation(
            product=IMPLEMENTATIONS[implementation],
            workload_id=contract["workload_id"],
            variant=contract["variant"],
            benchmark_contract_version=first["benchmark_contract_version"],
            implementation=implementation,
            execution_profile=contract["execution_profiles"].get(implementation),
            require_media_validation=True,
            require_hardware_environment=True,
        ),
        checksum_length=64,
    )
    campaign = extract_run_identity(first)
    if identity.tas_runtime != campaign.tas_runtime:
        raise ManifestContractError("TAS preflight differs from native runtime evidence")
    nvml = run["measured"].get("metrics", {}).get("nvml")
    if (shared_controls or nvml is not None) and (
        not isinstance(nvml, dict) or nvml.get("valid") is not True or nvml.get("errors")
    ):
        raise ManifestContractError(f"Invalid preflight product-output NVML evidence: {path}")
    if (
        identity.tuning_implementation_key() != campaign.tuning_implementation_key()
        or identity.frames != contract["product_output_frames"]
        or (shared_controls and identity.warmup_frames != campaign.warmup_frames)
        or run.get("errors")
        or not entry.get("output_sha256")
        or run["measured"]["output"]["sha256"] != entry["output_sha256"]
    ):
        raise ManifestContractError(f"Preflight {implementation} product-output identity changed")
    if implementation == "trtvideo" and (
        sdr_conversion(run) != contract["sdr_conversion"]
        or (shared_controls and run["parameters"].get("cuda_graph") is not False)
    ):
        raise ManifestContractError("Preflight product-output reference profile changed")
    return identity


def validate_preflight_quality(
    source: EvidencePaths,
    *,
    profile: dict[str, Any],
    reports: dict[str, dict[str, Any]],
    first: dict[str, dict[str, Any]],
    winner_contract: dict[str, Any],
) -> RunIdentity | None:
    """Apply workload limits with the preflight control and this specific TAS I/O path."""
    excluded = profile["status"] == "disqualified"
    inference_report = reports["inference_parity"]
    rejected_inference = excluded and inference_report.get("status") == "invalid"
    contract = {
        **winner_contract,
        "execution_profiles": {"vstrt": VSTRT_PROFILE, "tas": profile["execution_profile"]},
    }
    tensor_errors = []
    if rejected_inference:
        rows = validate_inference_report(
            inference_report, expectation=tensor_report_expectation(contract), rejected=True
        )
        if rows[IMPLEMENTATIONS["vstrt"]]["status"] != "valid":
            raise ManifestContractError("Preflight exclusion has no TAS-specific output failure")
        tensor_errors = rows[IMPLEMENTATIONS["tas"]]["errors"]
    if profile["errors"][: len(tensor_errors)] != tensor_errors:
        raise ManifestContractError("Preflight inference failure changed")
    product_errors = profile["errors"][len(tensor_errors) :]
    if "product_output" not in reports and (not rejected_inference or product_errors):
        raise ManifestContractError("Missing product-output evidence for TAS exclusion")
    # validate_preflight_summary has already proved ownership and receipt order for v2.
    # In v1 each profile owns both sets of controls.
    shared = profile["schema_version"] == 2
    controls = profile["control_sources"] if shared else {}
    directory = source.resolve(profile["result"]["path"]).parent
    products = {}
    for kind, report in reports.items():
        product = kind == "product_output"
        if product and product_errors:
            rows = validate_product_comparisons(report, contract, rejected=True)
            if (
                rows[IMPLEMENTATIONS["vstrt"]]["status"] != "valid"
                or rows[IMPLEMENTATIONS["tas"]].get("errors") != product_errors
            ):
                raise ManifestContractError("Preflight product-output failure is not TAS-specific")
        elif not (kind == "inference_parity" and rejected_inference):
            validate_winner_quality(kind, report, contract=contract)
        stage = "product-output" if product else "tensor-quality"
        owner = source.resolve(controls.get(stage, profile["result"])["path"]).parent
        if not product:
            verify_tensor_captures(
                source, directory / stage, report=report, contract=contract, controls=owner / stage
            )
            continue
        if report["reference"].get("implementation") != "trtvideo":
            raise ManifestContractError("Preflight reference implementation changed")
        entries = {item["implementation"]: item for item in report["comparisons"]}
        entries["trtvideo"] = report["reference"]
        for key, name in IMPLEMENTATIONS.items():
            base = (directory if key == "tas" else owner) / stage
            products[key] = _product_identity(
                source,
                base / key / "run-01/manifest.json",
                entry=entries[name],
                implementation=key,
                contract=contract,
                first=first[key],
                shared_controls=shared,
            )
    return None if excluded else products["tas"]
