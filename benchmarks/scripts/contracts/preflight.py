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
from benchmarks.scripts.contracts.winner_quality import (
    validate_product_comparisons,
    validate_winner_quality,
)
from benchmarks.scripts.quality.model_space import CaptureManifest, ModelSpaceError
from benchmarks.scripts.quality.preflight_tas import VSTRT_PROFILE
from benchmarks.scripts.runtime.io import read_verified_json
from benchmarks.scripts.tuning.evidence import EvidencePaths


def _check_capture(
    source: EvidencePaths,
    path: Path,
    *,
    entry: dict[str, Any],
    contract: dict[str, Any],
    scope: str,
    canonical_input: str | None,
) -> dict[int, str]:
    """Bind the scored report to the profile's captures without reading tensor binaries."""
    snapshot = read_verified_json(
        source.resolve(source.canonical(path)),
        sha256=entry.get("capture_manifest_sha256"),
        label=f"Preflight {entry['implementation']} capture",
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
        raise ManifestContractError(f"Preflight capture identity changed: {path}")
    inputs = {}
    for item in capture.artifacts:
        if list(item.shape) != contract["tensor_shapes"][item.stage]:
            raise ManifestContractError(f"Preflight capture shape changed: {path}")
        if item.stage == "input":
            inputs[item.frame_index] = item.sha256
    if sorted(inputs) != contract["model_space_frame_indices"]:
        raise ManifestContractError(f"Preflight capture frame indices changed: {path}")
    return inputs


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


def _inference_exclusion(report: dict[str, Any], profile: dict[str, Any]) -> list[str]:
    """Only a TAS-specific quality failure can remove this profile from the grid."""
    rows = report["comparisons"]
    if (
        not isinstance(rows, list)
        or len(rows) != 2
        or not all(isinstance(row, dict) for row in rows)
    ):
        raise ManifestContractError("Missing comparisons for TAS exclusion")
    failed = [row for row in rows if row.get("status") == "invalid"]
    if (
        report.get("status") != "invalid"
        or report.get("document_type") != "inference-parity"
        or len(failed) != 1
        or failed[0].get("implementation") != IMPLEMENTATIONS["tas"]
        or report.get("workload_id") != profile["identity"]["workload_id"]
        or report.get("variant") != profile["identity"]["variant"]
        or failed[0].get("execution_profile") != profile["execution_profile"]
        or report.get("publishable") is not False
    ):
        raise ManifestContractError("Preflight exclusion has no failed TAS quality gate")
    errors = failed[0].get("errors")
    if (
        not isinstance(errors, list)
        or not errors
        or not all(isinstance(e, str) and e.startswith("output frame ") for e in errors)
        or report.get("errors") != [f"TheAnimeScripter: {e}" for e in errors]
    ):
        raise ManifestContractError("Preflight exclusion has no TAS-specific output failure")
    return errors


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
    tensor_errors = _inference_exclusion(inference_report, profile) if rejected_inference else []
    if profile["errors"][: len(tensor_errors)] != tensor_errors:
        raise ManifestContractError("Preflight inference failure changed")
    product_errors = profile["errors"][len(tensor_errors) :]
    if "product_output" not in reports and (not rejected_inference or product_errors):
        raise ManifestContractError("Missing product-output evidence for TAS exclusion")
    contract = {
        **winner_contract,
        "execution_profiles": {"vstrt": VSTRT_PROFILE, "tas": profile["execution_profile"]},
    }
    # validate_preflight_summary has already proved ownership and receipt order for v2.
    # In v1 each profile owns both sets of controls.
    shared = profile["schema_version"] == 2
    controls = profile["control_sources"] if shared else {}
    directory = source.resolve(profile["result"]["path"]).parent
    products = {}
    for kind, report in reports.items():
        product = kind == "product_output"
        if product and product_errors:
            validate_product_comparisons(report, contract, tas_errors=product_errors)
        elif not (kind == "inference_parity" and rejected_inference):
            validate_winner_quality(kind, report, contract=contract)
        stage = "product-output" if product else "tensor-quality"
        owner = source.resolve(controls.get(stage, profile["result"])["path"]).parent
        if report["reference"].get("implementation") != "trtvideo":
            raise ManifestContractError("Preflight reference implementation changed")
        entries = {item["implementation"]: item for item in report["comparisons"]}
        entries["trtvideo"] = report["reference"]
        inputs = {}
        for key, name in IMPLEMENTATIONS.items():
            base = (directory if key == "tas" else owner) / stage
            if product:
                products[key] = _product_identity(
                    source,
                    base / key / "run-01/manifest.json",
                    entry=entries[name],
                    implementation=key,
                    contract=contract,
                    first=first[key],
                    shared_controls=shared,
                )
                continue
            inference = kind == "inference_parity" and key != "trtvideo"
            scope = "shared-input-inference" if inference else "production-preprocessing"
            inputs[key] = _check_capture(
                source,
                base / ("inference" if inference else "production") / key / "manifest.json",
                entry=entries[name],
                contract=contract,
                scope="production-reference" if key == "trtvideo" else scope,
                canonical_input=report["reference"]["capture_manifest_sha256"]
                if inference
                else None,
            )
        if kind == "inference_parity" and any(
            item != inputs["trtvideo"] for item in inputs.values()
        ):
            raise ManifestContractError("Preflight canonical input tensor differs")
    return None if excluded else products["tas"]
