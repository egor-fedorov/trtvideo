from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.scripts.campaign.core import PARTICIPANTS
from benchmarks.scripts.tuning.matrix import TunedMatrixError, verify_matrix
from tests.unit.benchmarks.video_evidence import SDR_CONVERSION, winner_reports

WORKLOAD = json.loads(Path("benchmarks/workloads/realesrgan_x2plus_madrid.json").read_text())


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
    profiles = {"vstrt": {"num_streams": 1}, "tas": {"writer": "ffmpeg"}}
    reports = winner_reports(
        WORKLOAD, variant, profiles, revision, {"vstrt": "b" * 64, "tas": "c" * 64}
    )
    for name, report in reports.items():
        path = directory / f"{name}.json"
        _write_json(path, report)
        quality[name] = {
            "path": path.relative_to(root).as_posix(),
            "sha256": _sha256(path),
        }
    base = {"workload_id": WORKLOAD["id"], "variant": variant, "benchmark_contract_version": 2}
    state = directory / "search-state.json"
    preflight = {"path": "tas-preflight/preflight.json", "sha256": "f" * 64}
    _write_json(state, {**base, "status": "complete", "tas_preflight": preflight})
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
            "tas_preflight": preflight,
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
            "workload_id": WORKLOAD["id"],
            "benchmark_contract_version": 2,
            "variant": variant,
            "assets": {"input_sha256": "i" * 64, "onnx_sha256": "o" * 64},
            "implementations": {
                key: {"engine_sha256": "e" * 64, "image_id": key} for key in PARTICIPANTS
            },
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
            "workload_id": WORKLOAD["id"],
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

    report = verify_matrix(root=tmp_path, campaign_reports=reports, workload=WORKLOAD)

    assert report["status"] == "valid"
    assert report["publishable"] is True
    assert set(report["variants"]) == {"720p", "1080p"}


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("quality", "SSIM must"),
        ("empty-conversion", "SDR conversion"),
        ("absent", "confirmed candidates"),
        ("malformed", "confirmed candidates"),
    ],
)
def test_matrix_rechecks_quality_and_selection_after_rehash(tmp_path, change, error):
    reports = {v: _resolution_evidence(tmp_path, v) for v in ("720p", "1080p")}
    wrapper = json.loads(reports["720p"].read_bytes())

    def replace(record, update):
        path = tmp_path / record["path"]
        value = json.loads(path.read_bytes())
        update(value)
        _write_json(path, value)
        record["sha256"] = _sha256(path)

    if change == "quality":

        def lower_ssim(report):
            report["comparisons"][1]["metrics"]["ssim"]["all"] = 0.2

        replace(wrapper["quality"]["product_output"], lower_ssim)
    elif change == "empty-conversion":
        replace(wrapper["campaign"], lambda c: c["parameters"].update(sdr_conversion={}))
        replace(
            wrapper["quality"]["inference_parity"],
            lambda q: q["reference"]["execution_profile"].update(sdr_conversion={}),
        )
    elif change == "absent":
        replace(wrapper["selection"], lambda s: s.pop("candidates"))
    else:
        replace(wrapper["selection"], lambda s: s.update(candidates=[None]))
    _write_json(reports["720p"], wrapper)
    with pytest.raises(TunedMatrixError, match=error):
        verify_matrix(root=tmp_path, campaign_reports=reports, workload=WORKLOAD)


def test_tuned_matrix_rejects_missing_resolution(tmp_path: Path) -> None:
    with pytest.raises(TunedMatrixError, match="exactly 720p and 1080p"):
        verify_matrix(
            root=tmp_path,
            workload=WORKLOAD,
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
        verify_matrix(root=tmp_path, campaign_reports=reports, workload=WORKLOAD)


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
        verify_matrix(root=tmp_path, campaign_reports=reports, workload=WORKLOAD)


@pytest.mark.parametrize("filename", ["selection.json", "search-state.json"])
def test_matrix_requires_original_selection_and_search_state(tmp_path, filename):
    reports = {v: _resolution_evidence(tmp_path, v) for v in ("720p", "1080p")}
    path = reports["720p"].parent / filename
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(TunedMatrixError, match=r"720p .*SHA256 changed"):
        verify_matrix(root=tmp_path, campaign_reports=reports, workload=WORKLOAD)
