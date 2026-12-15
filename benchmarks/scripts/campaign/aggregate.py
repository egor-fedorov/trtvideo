#!/usr/bin/env python3
"""Aggregate a rotated multi-product benchmark campaign."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from benchmarks.scripts.campaign.core import (
    CONFIG_NAME,
    EVENT_LOG_NAME,
    EXECUTION_PROFILES,
    IMPLEMENTATIONS,
    ROUND_ORDERS,
    CampaignEventError,
    load_campaign_config_snapshot,
    load_events_snapshot,
    validate_complete_event_log,
)
from benchmarks.scripts.campaign.report import render_markdown
from benchmarks.scripts.campaign.results import summarize_rounds
from benchmarks.scripts.contracts.manifest import (
    ManifestContractError as CampaignError,
)
from benchmarks.scripts.contracts.manifest import (
    RunExpectation,
    artifact_path,
    sdr_conversion,
    validate_run_manifest,
)
from benchmarks.scripts.contracts.model_space import (
    TensorComparisonExpectation,
    TensorReportExpectation,
    validate_inference_report,
    validate_preprocessing_report,
)
from benchmarks.scripts.contracts.repeatability import LumaMismatch, verify_repeats
from benchmarks.scripts.quality.product_output import (
    ProductOutputError,
    ProductOutputThresholds,
    investigate_luma_mismatch,
)
from benchmarks.scripts.runtime.environment import (
    relative_artifact_path,
    sha256_file,
    write_json,
)
from benchmarks.scripts.runtime.io import read_json_snapshot, read_verified_json

INFERENCE_PARITY_GAP = "Shared-input TensorRT inference parity is not verified yet"
PREPROCESSING_DIAGNOSTIC_GAP = "Production preprocessing diagnostics are not recorded yet"
PRODUCT_OUTPUT_GAP = "Product-output PSNR/SSIM and visual crops are not generated yet"


def _manifest_path(campaign_dir: Path, implementation: str, round_index: int) -> Path:
    return campaign_dir / implementation / f"round-{round_index:02d}" / "run-01" / "manifest.json"


def _load_rounds(
    campaign_dir: Path,
) -> tuple[list[dict[str, dict[str, Any]]], list[dict[str, str]]]:
    hashes = []
    rounds: list[dict[str, dict[str, Any]]] = []
    missing_started = False
    for round_index in ROUND_ORDERS:
        paths = {name: _manifest_path(campaign_dir, name, round_index) for name in IMPLEMENTATIONS}
        present = {name: path.is_file() for name, path in paths.items()}
        if not any(present.values()):
            missing_started = True
            continue
        if missing_started:
            raise CampaignError("Campaign rounds are not contiguous")
        missing = [name for name, exists in present.items() if not exists]
        if missing:
            raise CampaignError(f"Round {round_index} is incomplete; missing: {', '.join(missing)}")
        snapshots = {
            name: read_json_snapshot(path, error=CampaignError) for name, path in paths.items()
        }
        rounds.append({name: doc for name, (doc, _) in snapshots.items()})
        hashes.append({name: digest for name, (_, digest) in snapshots.items()})
    if len(rounds) not in {3, 5}:
        raise CampaignError(f"Campaign requires 3 or 5 complete rounds, got {len(rounds)}")
    return rounds, hashes


def _tensor_report_expectation(contract: dict[str, Any]) -> TensorReportExpectation:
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


def _validate_inference_report(
    path: Path,
    *,
    contract: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    report, digest = read_json_snapshot(path, error=CampaignError)
    validate_inference_report(
        report,
        expectation=_tensor_report_expectation(contract),
    )
    return {
        "status": "valid",
        "acceptance_gate": True,
        "report": relative_artifact_path(path, root),
        "sha256": digest,
    }


def _validate_preprocessing_report(
    path: Path,
    *,
    contract: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    report, digest = read_json_snapshot(path, error=CampaignError)
    validate_preprocessing_report(
        report,
        expectation=_tensor_report_expectation(contract),
    )
    return {
        "status": "complete",
        "acceptance_gate": False,
        "report": relative_artifact_path(path, root),
        "sha256": digest,
    }


def _validate_report_artifact(
    value: dict[str, Any],
    *,
    root: Path,
    path_key: str,
    hash_key: str,
    label: str,
) -> Path:
    relative_path = value.get(path_key)
    checksum = value.get(hash_key)
    if not isinstance(relative_path, str) or not relative_path:
        raise CampaignError(f"{label} has no artifact path")
    path = (root / relative_path).resolve()
    if path != root and root not in path.parents:
        raise CampaignError(f"{label} artifact path escapes the repository")
    if not path.is_file():
        raise CampaignError(f"{label} artifact is missing: {path}")
    if checksum != sha256_file(path):
        raise CampaignError(f"{label} artifact SHA256 changed")
    return path


def _validate_quality_run_manifest(
    record: dict[str, Any],
    *,
    root: Path,
    implementation: str,
    product: str,
    contract: dict[str, Any],
    first_run: dict[str, Any],
) -> None:
    label = f"Product-output {product}"
    path = artifact_path(root.resolve(), record.get("run_manifest"), label=label)
    manifest = read_verified_json(
        path, sha256=record.get("run_manifest_sha256"), label=label, error=CampaignError
    )
    expected_profile = (
        contract["execution_profiles"][implementation]
        if implementation in {"vstrt", "tas"}
        else None
    )
    identity = validate_run_manifest(
        manifest,
        expectation=RunExpectation(
            product=product,
            workload_id=contract["workload_id"],
            variant=contract["variant"],
            benchmark_contract_version=contract["benchmark_contract_version"],
            implementation=(implementation if expected_profile is not None else None),
            execution_profile=expected_profile,
            canonical_output_size=(
                contract["tensor_shapes"]["output"][2],
                contract["tensor_shapes"]["output"][1],
            ),
            require_workload_identity=False,
        ),
    )
    if implementation == "trtvideo" and sdr_conversion(manifest) != contract["sdr_conversion"]:
        raise CampaignError("Product-output trtvideo run changed SDR conversion")
    checks = {
        "frame count": (identity.frames, contract["product_output_frames"]),
        "output SHA256": (manifest["measured"]["output"]["sha256"], record.get("output_sha256")),
        "encoder contract": (identity.encoder, contract["encoder"]),
        "input SHA256": (identity.input_sha256, contract["input_sha256"]),
        "ONNX SHA256": (identity.onnx_sha256, contract["onnx_sha256"]),
        "engine SHA256": (
            identity.engine_sha256,
            contract["engine_hashes"][implementation],
        ),
        "image": (identity.image_id, contract["image_ids"][implementation]),
        "revision": (
            identity.repository_revision,
            contract["repository_revision"],
        ),
    }
    for label, (actual, expected) in checks.items():
        if actual != expected:
            raise CampaignError(f"Product-output {product} run changed {label}")
    if identity.frames == contract["frames"]:
        verify_repeats([first_run, manifest], label=f"{product} campaign vs product-output")


def _validate_product_output_report(
    path: Path,
    *,
    first_round: dict[str, dict[str, Any]],
    contract: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    report, digest = read_json_snapshot(path, error=CampaignError)
    checks = {
        "document type": (report.get("document_type"), "product-output-parity"),
        "status": (report.get("status"), "valid"),
        "publishable": (report.get("publishable"), True),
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
            raise CampaignError(f"Product-output report changed {label}")

    reference = report.get("reference")
    if not isinstance(reference, dict):
        raise CampaignError("Product-output report has no reference")
    _validate_quality_run_manifest(
        reference,
        root=root,
        implementation="trtvideo",
        product="trtvideo",
        contract=contract,
        first_run=first_round["trtvideo"],
    )

    comparisons = report.get("comparisons")
    if not isinstance(comparisons, list):
        raise CampaignError("Product-output report has no comparisons")
    by_implementation = {
        comparison.get("implementation"): comparison
        for comparison in comparisons
        if isinstance(comparison, dict)
    }
    expected_contracts = {
        "vs-mlrt": ("vstrt", contract["engine_hashes"]["vstrt"]),
        "TheAnimeScripter": ("tas", contract["engine_hashes"]["tas"]),
    }
    if set(by_implementation) != set(expected_contracts) or len(comparisons) != len(
        expected_contracts
    ):
        raise CampaignError("Product-output report comparison set changed")
    for implementation, (
        campaign_implementation,
        engine_sha256,
    ) in expected_contracts.items():
        comparison = by_implementation.get(implementation)
        if not isinstance(comparison, dict):
            raise CampaignError(f"Product-output report has no {implementation} comparison")
        if comparison.get("status") != "valid":
            raise CampaignError(f"Product-output report marks {implementation} as invalid")
        if comparison.get("engine_sha256") != engine_sha256:
            raise CampaignError(f"Product-output report changed {implementation} engine")
        _validate_quality_run_manifest(
            comparison,
            root=root,
            implementation=campaign_implementation,
            product=implementation,
            contract=contract,
            first_run=first_round[campaign_implementation],
        )
        metrics = comparison.get("metrics")
        if not isinstance(metrics, dict):
            raise CampaignError(f"Product-output report has no {implementation} metrics")
        try:
            errors = ProductOutputThresholds.from_dict(
                contract["product_output_thresholds"]
            ).evaluate(metrics, frames=contract["product_output_frames"])
        except ProductOutputError as exc:
            raise CampaignError(f"Product-output {implementation}: {exc}") from exc
        if errors or comparison.get("errors") or report.get("errors"):
            raise CampaignError(f"Product-output {implementation} failed quality checks: {errors}")
        for metric_name in ("psnr", "ssim"):
            metric = metrics.get(metric_name)
            if not isinstance(metric, dict):
                raise CampaignError(f"Product-output report has no {implementation} {metric_name}")
            _validate_report_artifact(
                metric,
                root=root,
                path_key="stats_path",
                hash_key="stats_sha256",
                label=f"Product-output {implementation} {metric_name} stats",
            )
            _validate_report_artifact(
                metric,
                root=root,
                path_key="ffmpeg_log",
                hash_key="ffmpeg_log_sha256",
                label=f"Product-output {implementation} {metric_name} log",
            )

    visual_crops = report.get("visual_crops")
    if not isinstance(visual_crops, dict):
        raise CampaignError("Product-output report has no visual crops")
    expected_products = {
        "trtvideo",
        "vs-mlrt",
        "TheAnimeScripter",
    }
    if set(visual_crops) != expected_products:
        raise CampaignError("Product-output visual crop implementations differ")
    expected_crop_count = len(contract["product_output_frame_indices"]) * len(
        contract["product_output_crop_names"]
    )
    for implementation, crops in visual_crops.items():
        if not isinstance(crops, list) or len(crops) != expected_crop_count:
            raise CampaignError(f"Product-output {implementation} visual crop set is incomplete")
        actual_keys = {
            (crop.get("frame_index"), crop.get("crop")) for crop in crops if isinstance(crop, dict)
        }
        expected_keys = {
            (frame_index, crop_name)
            for frame_index in contract["product_output_frame_indices"]
            for crop_name in contract["product_output_crop_names"]
        }
        if actual_keys != expected_keys:
            raise CampaignError(f"Product-output {implementation} visual crop contract changed")
        for crop in crops:
            _validate_report_artifact(
                crop,
                root=root,
                path_key="path",
                hash_key="sha256",
                label=f"Product-output {implementation} visual crop",
            )

    return {
        "status": "valid",
        "report": relative_artifact_path(path, root),
        "sha256": digest,
    }


def aggregate_campaign(
    campaign_dir: Path,
    *,
    root: Path,
    idle_seconds: float,
    execution_profile: str = "upstream-default",
    inference_report: Path | None = None,
    preprocessing_report: Path | None = None,
    product_output_report: Path | None = None,
) -> dict[str, Any]:
    """Validate and aggregate all completed rounds in one campaign directory."""
    if execution_profile not in EXECUTION_PROFILES:
        raise CampaignError(f"Unknown campaign execution profile: {execution_profile}")
    try:
        campaign_config, config_sha = load_campaign_config_snapshot(campaign_dir / CONFIG_NAME)
    except CampaignEventError as exc:
        raise CampaignError(f"Invalid campaign config: {exc}") from exc
    if campaign_config.execution_profile != execution_profile:
        raise CampaignError("Campaign config execution profile does not match aggregation request")
    rounds, hashes = _load_rounds(campaign_dir)
    events_path = campaign_dir / EVENT_LOG_NAME
    try:
        raw_events, events_sha = load_events_snapshot(events_path)
        events = validate_complete_event_log(
            raw_events,
            rounds=len(rounds),
            idle_seconds=idle_seconds,
        )
    except CampaignEventError as exc:
        raise CampaignError(f"Invalid campaign execution log: {exc}") from exc
    first = rounds[0]["trtvideo"]
    workload_asset = first.get("assets", {}).get("workload_manifest", {})
    workload_path = root / str(workload_asset.get("path", ""))
    if not workload_path.is_file():
        raise CampaignError(f"Canonical workload manifest not found: {workload_path}")
    workload = read_verified_json(
        workload_path,
        sha256=workload_asset.get("sha256"),
        label="Canonical workload manifest",
        error=CampaignError,
    )
    try:
        contract, results, publication_warnings = summarize_rounds(
            rounds,
            workload=workload,
            idle_seconds=idle_seconds,
            execution_profile=execution_profile,
        )
    except LumaMismatch as exc:
        raise CampaignError(
            investigate_luma_mismatch(exc, root=root, directory=campaign_dir)
        ) from exc
    expected_revision = os.environ.get("TRTVIDEO_BUILD_REVISION")
    if (
        expected_revision
        and expected_revision != "unknown"
        and contract["repository_revision"] != expected_revision
    ):
        raise CampaignError("Campaign repository revision does not match the aggregator image")

    quality: dict[str, Any] = {}
    publication_errors = [
        INFERENCE_PARITY_GAP,
        PREPROCESSING_DIAGNOSTIC_GAP,
        PRODUCT_OUTPUT_GAP,
    ]
    if inference_report is not None:
        quality["inference_parity"] = _validate_inference_report(
            inference_report,
            contract=contract,
            root=root,
        )
        publication_errors.remove(INFERENCE_PARITY_GAP)
    if preprocessing_report is not None:
        quality["preprocessing_diagnostic"] = _validate_preprocessing_report(
            preprocessing_report,
            contract=contract,
            root=root,
        )
        publication_errors.remove(PREPROCESSING_DIAGNOSTIC_GAP)
    if product_output_report is not None:
        try:
            quality["product_output"] = _validate_product_output_report(
                product_output_report,
                contract=contract,
                first_round=rounds[0],
                root=root,
            )
        except LumaMismatch as exc:
            raise CampaignError(
                investigate_luma_mismatch(exc, root=root, directory=campaign_dir)
            ) from exc
        publication_errors.remove(PRODUCT_OUTPUT_GAP)
    publication_ready = results["status"] == "valid" and not publication_errors
    summary = {
        "schema_version": 1,
        "document_type": "benchmark-campaign",
        **results,
        "scope": "rotated-campaign",
        "participants": list(campaign_config.participants),
        "execution_profile": execution_profile,
        "publishable": publication_ready,
        "publication": {
            "ready": publication_ready,
            "errors": publication_errors,
            "warnings": publication_warnings,
        },
        "execution": {
            "config": relative_artifact_path(campaign_dir / CONFIG_NAME, root),
            "config_sha256": config_sha,
            "runner_arguments": dict(campaign_config.implementation_arguments),
            "event_log": relative_artifact_path(events_path, root),
            "event_log_sha256": events_sha,
        },
        "quality": quality,
        "rounds": [
            {
                "index": index,
                "order": [event.implementation for event in events if event.round_index == index],
                "manifest_sha256": hashes[index - 1],
                "manifests": {
                    name: relative_artifact_path(_manifest_path(campaign_dir, name, index), root)
                    for name in IMPLEMENTATIONS
                },
            }
            for index in range(1, len(rounds) + 1)
        ],
    }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate a rotated benchmark campaign")
    parser.add_argument("--campaign-dir", required=True)
    parser.add_argument("--root", default="/app")
    parser.add_argument("--idle-seconds", type=float, required=True)
    parser.add_argument(
        "--execution-profile",
        choices=EXECUTION_PROFILES,
        required=True,
    )
    parser.add_argument("--json", default=None)
    parser.add_argument("--markdown", default=None)
    parser.add_argument(
        "--inference-report",
        default=None,
        help="Optional valid shared-input inference report for this exact campaign",
    )
    parser.add_argument(
        "--preprocessing-report",
        default=None,
        help="Optional complete preprocessing diagnostic for this exact campaign",
    )
    parser.add_argument(
        "--product-output-report",
        default=None,
        help="Optional valid product-output parity report for this exact campaign",
    )
    parser.add_argument(
        "--request-extra-exit-code",
        action="store_true",
        help="Exit with code 3 when two extra rotated rounds are required",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    campaign_dir = Path(args.campaign_dir)
    json_path = Path(args.json) if args.json else campaign_dir / "campaign.json"
    markdown_path = Path(args.markdown) if args.markdown else campaign_dir / "results.md"
    try:
        summary = aggregate_campaign(
            campaign_dir,
            root=Path(args.root),
            idle_seconds=args.idle_seconds,
            execution_profile=args.execution_profile,
            inference_report=(Path(args.inference_report) if args.inference_report else None),
            preprocessing_report=(
                Path(args.preprocessing_report) if args.preprocessing_report else None
            ),
            product_output_report=(
                Path(args.product_output_report) if args.product_output_report else None
            ),
        )
        write_json(json_path, summary)
        markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    except (CampaignError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    print(
        f"Campaign {summary['status']}: {len(summary['rounds'])} rotated rounds; "
        f"results: {json_path}",
        file=sys.stderr,
    )
    if summary["needs_extra_runs"] and args.request_extra_exit_code:
        sys.exit(3)
    if summary["status"] == "unstable":
        sys.exit(2)


if __name__ == "__main__":
    main()
