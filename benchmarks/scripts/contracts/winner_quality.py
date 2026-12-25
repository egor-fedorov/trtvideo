"""Identity shared by the matrix producer and consumer of final quality reports."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from benchmarks.scripts.campaign.core import IMPLEMENTATIONS, PARTICIPANTS
from benchmarks.scripts.contracts.manifest import (
    ManifestContractError,
    RunExpectation,
    RunIdentity,
    validate_run_manifest,
    validate_sdr_conversion,
)
from benchmarks.scripts.contracts.model_space import (
    TensorComparisonExpectation,
    TensorReportExpectation,
    validate_inference_report,
    validate_preprocessing_report,
)
from benchmarks.scripts.contracts.numbers import is_integer
from benchmarks.scripts.quality.product_output import (
    ProductOutputError,
    ProductOutputThresholds,
    product_rejection_conflict,
)
from benchmarks.scripts.runtime.io import read_verified_json, verify_file
from benchmarks.scripts.workloads.manifest import WorkloadError, find_clip_variant

WINNER_QUALITY_TYPES = {
    "inference_parity": ("inference-parity", "valid", True),
    "preprocessing_diagnostic": ("preprocessing-diagnostic", "complete", False),
    "product_output": ("product-output-parity", "valid", None),
}


def quality_requirements(workload: dict[str, Any], clip: dict[str, Any]) -> dict[str, Any]:
    """Take thresholds and coverage from the workload, never the scored report."""
    output = clip["benchmark_output"]
    model_space = workload["quality"]["model_space"]
    product = workload["quality"]["product_output"]
    return {
        "product_output_frames": workload["clip"]["frames"],
        "tensor_shapes": {
            "input": [3, clip["height"], clip["width"]],
            "output": [3, output["height"], output["width"]],
        },
        "model_space_thresholds": model_space["inference"]["output_thresholds"],
        "model_space_frame_indices": model_space["frame_indices"],
        "model_space_contract_version": model_space["contract_version"],
        "product_output_frame_indices": product["frame_indices"],
        "product_output_thresholds": product["thresholds"],
        "product_output_crop_names": [crop["name"] for crop in product.get("crops", [])],
    }


def winner_contract(campaign: dict[str, Any], workload: dict[str, Any]) -> dict[str, Any]:
    """Recover the aggregation contract from a campaign and its canonical workload."""
    try:
        if campaign["workload_id"] != workload["id"]:
            raise ManifestContractError("Campaign workload differs from quality contract")
        clip = find_clip_variant(workload, campaign["variant"])
        requirements = quality_requirements(workload, clip)
        params = campaign["parameters"]
        version = params["tensor_quality_contract_version"]
        if not is_integer(version) or version != requirements["model_space_contract_version"]:
            raise ManifestContractError("Campaign tensor quality contract version changed")
        runs = campaign["implementations"]
        return {
            **requirements,
            "workload_id": workload["id"],
            "variant": campaign["variant"],
            "repository_revision": campaign["environment"]["repository_revision"],
            "input_sha256": campaign["assets"]["input_sha256"],
            "onnx_sha256": campaign["assets"]["onnx_sha256"],
            "execution_profile": campaign["execution_profile"],
            "execution_profiles": params["execution_profiles"],
            "sdr_conversion": validate_sdr_conversion(params.get("sdr_conversion")),
            "engine_hashes": {key: runs[key]["engine_sha256"] for key in PARTICIPANTS},
            "image_ids": {key: runs[key]["image_id"] for key in PARTICIPANTS},
        }
    except (WorkloadError, KeyError, TypeError) as exc:
        raise ManifestContractError(f"Incomplete winner quality contract: {exc}") from exc


def tensor_report_expectation(contract: dict[str, Any]) -> TensorReportExpectation:
    return TensorReportExpectation(
        workload_id=contract["workload_id"],
        variant=contract["variant"],
        contract_version=contract["model_space_contract_version"],
        input_sha256=contract["input_sha256"],
        onnx_sha256=contract["onnx_sha256"],
        comparisons=(
            TensorComparisonExpectation(
                implementation="vs-mlrt",
                engine_sha256=contract["engine_hashes"]["vstrt"],
                image_id=contract["image_ids"]["vstrt"],
                repository_revision=contract["repository_revision"],
                execution_profile=contract["execution_profiles"]["vstrt"],
            ),
            TensorComparisonExpectation(
                implementation="TheAnimeScripter",
                engine_sha256=contract["engine_hashes"]["tas"],
                image_id=contract["image_ids"]["tas"],
                repository_revision=contract["repository_revision"],
                execution_profile=contract["execution_profiles"]["tas"],
            ),
        ),
        execution_profile=contract["execution_profile"],
        frame_indices=contract["model_space_frame_indices"],
        tensor_shapes=contract["tensor_shapes"],
        output_thresholds=contract["model_space_thresholds"],
        reference_engine_sha256=contract["engine_hashes"]["trtvideo"],
        reference_image_id=contract["image_ids"]["trtvideo"],
        reference_revision=contract["repository_revision"],
        reference_source_dirty="0",
        reference_execution_profile={
            "execution_profile": contract["execution_profile"],
            "cuda_graph": False,
            "sdr_conversion": contract["sdr_conversion"],
        },
    )


def validate_product_comparisons(
    report: dict[str, Any], contract: dict[str, Any], *, rejected: bool = False
) -> dict[str, dict[str, Any]]:
    """Check all product scores independently of access to the original FFmpeg logs."""
    if not isinstance(report.get("assets"), dict) or not isinstance(report.get("reference"), dict):
        raise ManifestContractError("Product-output report has no assets or reference")
    checks = {
        "document type": (report.get("document_type"), "product-output-parity"),
        "status": (report.get("status"), "invalid" if rejected else "valid"),
        "publishable": (report.get("publishable"), not rejected),
        "workload": (report.get("workload_id"), contract["workload_id"]),
        "variant": (report.get("variant"), contract["variant"]),
        "input SHA256": (
            report.get("assets", {}).get("input_sha256"),
            contract["input_sha256"],
        ),
        "ONNX SHA256": (
            report.get("assets", {}).get("onnx_sha256"),
            contract["onnx_sha256"],
        ),
        "frame indices": (
            report.get("frame_indices"),
            contract["product_output_frame_indices"],
        ),
        "thresholds": (
            report.get("thresholds"),
            contract["product_output_thresholds"],
        ),
        "reference engine": (
            report.get("reference", {}).get("engine_sha256"),
            contract["engine_hashes"]["trtvideo"],
        ),
    }
    for label, (actual, expected) in checks.items():
        if actual != expected:
            raise ManifestContractError(f"Product-output report changed {label}")

    if report["reference"].get("implementation") != "trtvideo":
        raise ManifestContractError("Product-output reference changed")
    comparisons = report.get("comparisons")
    if not isinstance(comparisons, list):
        raise ManifestContractError("Product-output report has no comparisons")
    by_implementation = {
        item["implementation"]: item
        for item in comparisons
        if isinstance(item, dict) and isinstance(item.get("implementation"), str)
    }
    external = {product: key for key, product in IMPLEMENTATIONS.items() if key != "trtvideo"}
    if set(by_implementation) != set(external) or len(comparisons) != len(external):
        raise ManifestContractError("Product-output report comparison set changed")
    report_errors: list[str] = []
    for implementation, comparison in by_implementation.items():
        key = external[implementation]
        if comparison.get("engine_sha256") != contract["engine_hashes"][key]:
            raise ManifestContractError(f"Product-output report changed {implementation} engine")
        metrics = comparison.get("metrics")
        if not isinstance(metrics, dict):
            raise ManifestContractError(f"Product-output report has no {implementation} metrics")
        try:
            errors = ProductOutputThresholds.from_dict(
                contract["product_output_thresholds"]
            ).evaluate(metrics, frames=contract["product_output_frames"])
        except ProductOutputError as exc:
            raise ManifestContractError(f"Product-output {implementation}: {exc}") from exc
        if (
            (errors and not rejected)
            or comparison.get("status") != ("invalid" if errors else "valid")
            or comparison.get("errors", []) != errors
        ):
            raise ManifestContractError(
                f"Product-output {implementation} failed quality checks: expected errors {errors}"
            )
        report_errors.extend(f"{implementation}: {e}" for e in errors)
    if bool(report_errors) != rejected or report.get("errors", []) != report_errors:
        raise ManifestContractError("Product-output report has unaccounted errors")
    if rejected and (conflict := product_rejection_conflict(report)):
        raise ManifestContractError(conflict)
    return by_implementation


def verify_product_output_files(
    report: dict[str, Any],
    *,
    resolve: Callable[[str], Path],
    contract: dict[str, Any] | None = None,
) -> dict[str, RunIdentity]:
    """Follow the run, metric and crop references without reopening any MP4."""
    identities: dict[str, RunIdentity] = {}

    def verify_run(entry: dict[str, Any]) -> None:
        path = resolve(entry["run_manifest"])
        if contract is None:
            verify_file(path, entry["run_manifest_sha256"])
            return
        run = read_verified_json(
            path,
            sha256=entry["run_manifest_sha256"],
            label="Winner product-output",
            error=ManifestContractError,
        )
        name = next(
            key for key, product in IMPLEMENTATIONS.items() if product == entry["implementation"]
        )
        identity = validate_run_manifest(
            run,
            expectation=RunExpectation(
                product=entry["implementation"],
                workload_id=contract["workload_id"],
                variant=contract["variant"],
                benchmark_contract_version=contract.get("benchmark_contract_version"),
                implementation=name,
                execution_profile=contract["execution_profiles"].get(name),
                require_media_validation=True,
            ),
            checksum_length=64,
        )
        if (
            identity.image_id != contract["image_ids"][name]
            or identity.repository_revision != contract["repository_revision"]
        ):
            raise ManifestContractError(f"Winner {name} changed implementation evidence")
        if (
            identity.frames != contract["product_output_frames"]
            or identity.engine_sha256 != contract["engine_hashes"][name]
            or identity.input_sha256 != contract["input_sha256"]
            or identity.onnx_sha256 != contract["onnx_sha256"]
            or not isinstance(entry.get("output_sha256"), str)
            or len(entry["output_sha256"]) != 64
            or run["measured"]["output"]["sha256"] != entry["output_sha256"]
            or (
                "execution_profile" in entry
                and name != "trtvideo"
                and entry["execution_profile"] != contract["execution_profiles"][name]
            )
        ):
            raise ManifestContractError(f"Winner {name} product-output identity changed")
        identities[name] = identity

    verify_run(report["reference"])
    comparisons = report["comparisons"]
    expected = set(IMPLEMENTATIONS.values()) - {"trtvideo"}
    if (
        not isinstance(comparisons, list)
        or len(comparisons) != len(expected)
        or {item["implementation"] for item in comparisons} != expected
    ):
        raise ValueError("Incomplete product-output comparisons")
    for comparison in comparisons:
        verify_run(comparison)
        for key in ("psnr", "ssim"):
            metric = comparison["metrics"][key]
            verify_file(resolve(metric["stats_path"]), metric["stats_sha256"])
            verify_file(resolve(metric["ffmpeg_log"]), metric["ffmpeg_log_sha256"])
    for product in IMPLEMENTATIONS.values():
        crops = report["visual_crops"][product]
        if not isinstance(crops, list) or not crops:
            raise ValueError(f"Missing product-output crops for {product}")
        for crop in crops:
            verify_file(resolve(crop["path"]), crop["sha256"])
    return identities


def validate_winner_quality(
    name: str,
    report: dict[str, Any],
    *,
    contract: dict[str, Any],
) -> None:
    document_type, status, gate = WINNER_QUALITY_TYPES[name]
    if (
        report.get("document_type") != document_type
        or report.get("status") != status
        or report.get("errors") != []
        or report.get("publishable") is not True
        or report.get("workload_id") != contract["workload_id"]
        or report.get("variant") != contract["variant"]
    ):
        raise ManifestContractError(f"{name} quality evidence is not publishable")
    conversion = validate_sdr_conversion(contract.get("sdr_conversion"))
    if gate is None:
        validate_product_comparisons(report, contract)
        return
    tensor_version = contract["model_space_contract_version"]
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
    if not isinstance(profile, dict) or profile.get("sdr_conversion") != conversion:
        raise ManifestContractError(f"{name} changed SDR conversion")
    validate = validate_inference_report if gate else validate_preprocessing_report
    validate(report, expectation=tensor_report_expectation(contract))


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
    preflight = selection.get("tas_preflight")
    if not isinstance(preflight, dict) or not preflight or preflight != state.get("tas_preflight"):
        raise ManifestContractError(
            "Selection and search state refer to different TAS preflight evidence"
        )
    candidates = selection.get("candidates")
    if not isinstance(candidates, list) or not all(isinstance(item, dict) for item in candidates):
        raise ManifestContractError("Selection has invalid confirmed candidates")
    profiles = campaign.get("parameters", {}).get("execution_profiles", {})
    for name, winner in winners.items():
        profile = winner.get("execution_profile") if isinstance(winner, dict) else None
        if not isinstance(profile, dict) or not profile or profile != profiles.get(name):
            raise ManifestContractError(f"{name} winner execution profile differs from campaign")
        matches = [
            c
            for c in candidates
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
