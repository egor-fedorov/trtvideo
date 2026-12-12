from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.scripts.tuning.matrix import TunedMatrixError, verify_matrix
from tests.unit.benchmarks.video_evidence import SDR_CONVERSION


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolution_evidence(
    root: Path,
    variant: str,
    *,
    revision: str = "a" * 40,
) -> Path:
    directory = root / "artefacts" / variant
    quality = {}
    quality_contracts = {
        "inference_parity": ("valid", True),
        "preprocessing_diagnostic": ("complete", False),
        "product_output": ("valid", None),
    }
    for name, (status, acceptance_gate) in quality_contracts.items():
        path = directory / f"{name}.json"
        report = {
            "document_type": {
                "product_output": "product-output-parity",
                "preprocessing_diagnostic": "preprocessing-diagnostic",
                "inference_parity": "inference-parity",
            }[name],
            "workload_id": "workload-v1",
            "errors": [],
            "status": status,
            "publishable": True,
            "variant": variant,
        }
        if acceptance_gate is not None:
            report["acceptance_gate"] = acceptance_gate
            report["reference"] = {"execution_profile": {"sdr_conversion": SDR_CONVERSION}}
            report["contract_version"] = 3
        _write_json(
            path,
            report,
        )
        quality[name] = {
            "path": path.relative_to(root).as_posix(),
            "sha256": _sha256(path),
        }
    base = {"workload_id": "workload-v1", "variant": variant, "benchmark_contract_version": 2}
    state = directory / "search-state.json"
    _write_json(state, {**base, "status": "complete"})
    profiles = {"vstrt": {"num_streams": 1}, "tas": {"writer": "ffmpeg"}}
    winners = {
        k: {"candidate_id": k, "execution_profile": profile} for k, profile in profiles.items()
    }
    selection = directory / "selection.json"
    _write_json(
        selection,
        {
            **base,
            "status": "valid",
            "winners": winners,
            "candidates": [
                {**winner, "implementation": k, "status": "eligible"}
                for k, winner in winners.items()
            ],
            "search": {"path": state.relative_to(root).as_posix(), "sha256": _sha256(state)},
        },
    )
    campaign_path = directory / "campaign.json"
    _write_json(
        campaign_path,
        {
            "status": "valid",
            "publishable": True,
            "execution_profile": "tuned",
            "workload_id": "workload-v1",
            "benchmark_contract_version": 2,
            "variant": variant,
            "parameters": {
                "tensor_quality_contract_version": 3,
                "sdr_conversion": SDR_CONVERSION,
                "execution_profiles": profiles,
            },
            "quality": {
                k: {"report": v["path"], "sha256": v["sha256"]} for k, v in quality.items()
            },
            "environment": {
                "repository_revision": revision,
                "gpu": {
                    "name": "NVIDIA GeForce RTX 3090",
                    "driver_version": "595.71",
                    "power_limit_w": 350.0,
                },
            },
        },
    )
    wrapper_path = directory / "final-campaign.json"
    _write_json(
        wrapper_path,
        {
            "schema_version": 3,
            "document_type": "tuned-winner-campaign",
            "status": "valid",
            "publishable": False,
            "workload_id": "workload-v1",
            "variant": variant,
            "winners": winners,
            "selection": {
                "path": selection.relative_to(root).as_posix(),
                "sha256": _sha256(selection),
            },
            "quality": quality,
            "campaign": {
                "path": campaign_path.relative_to(root).as_posix(),
                "sha256": _sha256(campaign_path),
            },
        },
    )
    return wrapper_path


def test_tuned_matrix_requires_both_valid_resolutions(tmp_path: Path) -> None:
    reports = {variant: _resolution_evidence(tmp_path, variant) for variant in ("720p", "1080p")}

    report = verify_matrix(root=tmp_path, campaign_reports=reports)

    assert report["status"] == "valid"
    assert report["publishable"] is True
    assert set(report["variants"]) == {"720p", "1080p"}


def test_tuned_matrix_rejects_missing_resolution(tmp_path: Path) -> None:
    with pytest.raises(TunedMatrixError, match="exactly 720p and 1080p"):
        verify_matrix(
            root=tmp_path,
            campaign_reports={"1080p": _resolution_evidence(tmp_path, "1080p")},
        )


@pytest.mark.parametrize(
    ("name", "field", "value"),
    [
        ("product_output", "workload_id", "other-workload"),
        ("product_output", "document_type", "inference-parity"),
        ("inference_parity", "acceptance_gate", 1),
        ("preprocessing_diagnostic", "reference", {"execution_profile": {"sdr_conversion": {}}}),
        ("inference_parity", "contract_version", 3.0),
        ("preprocessing_diagnostic", "errors", ["incomplete capture"]),
    ],
)
def test_matrix_rechecks_quality_even_with_matching_hash(tmp_path, name, field, value):
    reports = {v: _resolution_evidence(tmp_path, v) for v in ("720p", "1080p")}
    wrapper = json.loads(reports["720p"].read_bytes())
    record = wrapper["quality"][name]
    path = tmp_path / record["path"]
    _write_json(path, {**json.loads(path.read_bytes()), field: value})
    record["sha256"] = _sha256(path)
    _write_json(reports["720p"], wrapper)
    with pytest.raises(TunedMatrixError, match=name):
        verify_matrix(root=tmp_path, campaign_reports=reports)


def test_tuned_matrix_rejects_cross_resolution_revision_drift(
    tmp_path: Path,
) -> None:
    reports = {
        "720p": _resolution_evidence(tmp_path, "720p"),
        "1080p": _resolution_evidence(
            tmp_path,
            "1080p",
            revision="b" * 40,
        ),
    }

    with pytest.raises(TunedMatrixError, match="revision"):
        verify_matrix(root=tmp_path, campaign_reports=reports)


@pytest.mark.parametrize("filename", ["selection.json", "search-state.json"])
def test_matrix_requires_original_selection_and_search_state(tmp_path, filename):
    reports = {v: _resolution_evidence(tmp_path, v) for v in ("720p", "1080p")}
    path = reports["720p"].parent / filename
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(TunedMatrixError, match=r"720p .*SHA256 changed"):
        verify_matrix(root=tmp_path, campaign_reports=reports)
