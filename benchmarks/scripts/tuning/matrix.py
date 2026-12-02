"""Verify that tuned publication evidence covers both canonical resolutions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from benchmarks.scripts.contracts.manifest import ManifestContractError, artifact_path
from benchmarks.scripts.runtime.io import read_json_object, read_verified_json

REQUIRED_VARIANTS = ("720p", "1080p")


class TunedMatrixError(RuntimeError):
    """Raised when tuned resolution evidence cannot be published together."""


def _load_json(path: Path) -> dict[str, Any]:
    return read_json_object(path, error=TunedMatrixError)


def _verified_artifact(
    root: Path,
    value: Any,
    *,
    label: str,
) -> tuple[Path, dict[str, Any]]:
    if not isinstance(value, dict):
        raise TunedMatrixError(f"{label} evidence is missing")
    try:
        path = artifact_path(root, value.get("path"), label=label)
    except ManifestContractError as exc:
        raise TunedMatrixError(str(exc)) from exc
    if not path.is_file():
        raise TunedMatrixError(f"{label} artifact is missing: {path}")
    return path, read_verified_json(
        path, sha256=value.get("sha256"), label=label, error=TunedMatrixError
    )


def verify_matrix(
    *,
    root: Path,
    campaign_reports: dict[str, Path],
) -> dict[str, Any]:
    """Validate two final tuned resolution reports as one publication unit."""
    root = root.resolve()
    if set(campaign_reports) != set(REQUIRED_VARIANTS):
        raise TunedMatrixError("Tuned matrix requires exactly 720p and 1080p")

    entries: dict[str, dict[str, Any]] = {}
    shared_contract: tuple[Any, ...] | None = None
    for variant in REQUIRED_VARIANTS:
        wrapper_path = campaign_reports[variant].resolve()
        wrapper = _load_json(wrapper_path)
        checks = {
            "schema version": (wrapper.get("schema_version"), 3),
            "document type": (
                wrapper.get("document_type"),
                "tuned-winner-campaign",
            ),
            "status": (wrapper.get("status"), "valid"),
            "variant": (wrapper.get("variant"), variant),
        }
        for label, (actual, expected) in checks.items():
            if actual != expected:
                raise TunedMatrixError(
                    f"{variant} final campaign {label} changed ({actual!r} != {expected!r})"
                )
        winners = wrapper.get("winners")
        if not isinstance(winners, dict) or set(winners) != {"vstrt", "tas"}:
            raise TunedMatrixError(f"{variant} tuned matrix must contain vstrt and tas winners")
        campaign_path, campaign = _verified_artifact(
            root,
            wrapper.get("campaign"),
            label=f"{variant} campaign",
        )
        if (
            campaign.get("status") != "valid"
            or campaign.get("publishable") is not True
            or campaign.get("execution_profile") != "tuned"
        ):
            raise TunedMatrixError(f"{variant} tuned campaign is not publishable")
        if campaign.get("variant") != variant:
            raise TunedMatrixError(f"{variant} campaign variant changed")
        quality = wrapper.get("quality")
        if not isinstance(quality, dict):
            raise TunedMatrixError(f"{variant} full quality evidence is missing")
        quality_records = {}
        tensor_quality_contract_version = campaign.get("parameters", {}).get(
            "tensor_quality_contract_version"
        )
        quality_contracts = {
            "inference_parity": ("valid", True),
            "preprocessing_diagnostic": ("complete", False),
            "product_output": ("valid", None),
        }
        for name, (expected_status, expected_gate) in quality_contracts.items():
            quality_path, quality_report = _verified_artifact(
                root,
                quality.get(name),
                label=f"{variant} {name}",
            )
            if (
                quality_report.get("status") != expected_status
                or quality_report.get("publishable") is not True
                or quality_report.get("variant") != variant
            ):
                raise TunedMatrixError(f"{variant} {name} quality evidence is not valid")
            if (
                expected_gate is not None
                and quality_report.get("acceptance_gate") is not expected_gate
            ):
                raise TunedMatrixError(f"{variant} {name} acceptance role changed")
            if (
                name != "product_output"
                and quality_report.get("contract_version") != tensor_quality_contract_version
            ):
                raise TunedMatrixError(f"{variant} {name} contract version changed")
            quality_records[name] = {
                "path": quality_path.relative_to(root).as_posix(),
                "sha256": quality[name]["sha256"],
            }

        environment = campaign.get("environment", {})
        gpu = environment.get("gpu", {})
        contract = (
            campaign.get("workload_id"),
            campaign.get("benchmark_contract_version"),
            campaign.get("parameters", {}).get("tensor_quality_contract_version"),
            environment.get("repository_revision"),
            gpu.get("name"),
            gpu.get("driver_version"),
            gpu.get("power_limit_w"),
        )
        if shared_contract is None:
            shared_contract = contract
        elif contract != shared_contract:
            raise TunedMatrixError(
                "720p and 1080p evidence changed workload, quality, revision, or GPU contract"
            )
        entries[variant] = {
            "winners": wrapper.get("winners"),
            "campaign": {
                "path": campaign_path.relative_to(root).as_posix(),
                "sha256": wrapper["campaign"]["sha256"],
            },
            "quality": quality_records,
        }

    assert shared_contract is not None
    return {
        "schema_version": 3,
        "document_type": "tuned-publication-matrix",
        "status": "valid",
        "publishable": True,
        "scope": "cross-resolution-tuned-publication",
        "workload_id": shared_contract[0],
        "benchmark_contract_version": shared_contract[1],
        "tensor_quality_contract_version": shared_contract[2],
        "environment": {
            "repository_revision": shared_contract[3],
            "gpu": {
                "name": shared_contract[4],
                "driver_version": shared_contract[5],
                "power_limit_w": shared_contract[6],
            },
        },
        "variants": entries,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--campaign-720p", required=True)
    parser.add_argument("--campaign-1080p", required=True)
    parser.add_argument("--output", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        report = verify_matrix(
            root=Path(args.root),
            campaign_reports={
                "720p": Path(args.campaign_720p),
                "1080p": Path(args.campaign_1080p),
            },
        )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, TunedMatrixError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
    print(f"Tuned publication matrix valid: {output}")


if __name__ == "__main__":
    main()
