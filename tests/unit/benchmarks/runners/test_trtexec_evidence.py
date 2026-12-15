"""Verify model selection before GPU initialization and after copying diagnostics."""

import argparse
import json
from pathlib import Path

import pytest

from benchmarks.scripts.contracts.benchmark import CompetitorError
from benchmarks.scripts.contracts.engine import EngineContractError
from benchmarks.scripts.report.publish_diagnostics import (
    CANONICAL_ROOT,
    DiagnosticPublicationError,
    EvidenceSource,
    _verify_trtexec_assets,
)
from benchmarks.scripts.runners import trtexec
from benchmarks.scripts.runtime.io import sha256_file, write_json
from trtvideo.artifacts import locked_directory

BASE = "realesrgan_x2plus_madrid"


@pytest.fixture
def diagnostic(tmp_path, monkeypatch):
    manifest_path = Path(f"benchmarks/workloads/{BASE}.json")
    raw = manifest_path.read_bytes()
    workload = json.loads(raw)
    monkeypatch.chdir(tmp_path)
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_bytes(raw)
    onnx = Path(workload["model"]["variants"][0]["fp16_path"])
    onnx.parent.mkdir(parents=True)
    onnx.write_bytes(b"RealESRGAN")
    engine = Path("models/test.engine")
    engine.write_bytes(b"TensorRT")
    sidecar = {
        "engine_sha256": sha256_file(engine),
        "model_sha256": sha256_file(onnx),
        "input": {"shape": [1, 3, 720, 1280], "dtype": "DataType.FLOAT"},
        "output": {"shape": [1, 3, 1440, 2560], "dtype": "DataType.FLOAT"},
        "input_profile": None,
        "io_precision": "fp32",
    }
    write_json(
        Path(workload["lock_path"]),
        {
            "workload_id": workload["id"],
            "assets": [
                {"kind": "onnx", "variant": "720p", "path": str(onnx), "sha256": sha256_file(onnx)}
            ],
        },
    )
    args = argparse.Namespace(
        engine=str(engine),
        onnx=str(onnx),
        variant="720p",
        manifest=str(manifest_path),
        output_dir=str(CANONICAL_ROOT / "trtexec" / f"{BASE}-720p"),
    )
    return args, workload, sidecar


@pytest.mark.parametrize(
    "fault", ["wrong-model", "other-path", "shape", "precision", "binding", "profile", "wrong-lock"]
)
def test_trtexec_rejects_mismatched_engine_before_nvml(diagnostic, monkeypatch, fault):
    args, workload, sidecar = diagnostic
    if fault == "wrong-model":
        other = Path("models/span.onnx")
        other.write_bytes(b"SPAN")
        sidecar["model_sha256"] = sha256_file(other)
    elif fault == "other-path":
        args.onnx = "models/span.onnx"
    elif fault == "shape":
        sidecar["input"]["shape"] = [1, 3, 1080, 1920]
    elif fault == "precision":
        sidecar["io_precision"] = "fp16"
    elif fault == "binding":
        sidecar["output"]["dtype"] = "DataType.HALF"
    elif fault == "profile":
        sidecar["input_profile"] = {"min": [1, 3, 720, 1280]}
    else:
        Path(args.onnx).write_bytes(b"unexpected graph")
        sidecar["model_sha256"] = sha256_file(Path(args.onnx))
    write_json(Path(args.engine + ".json"), sidecar)
    monkeypatch.setattr(trtexec, "NvmlSampler", lambda *_: pytest.fail("initialized NVML"))
    with pytest.raises(EngineContractError):
        trtexec._run_suite(args, {"parameters": {}}, workload)
    assert not Path(args.output_dir).exists()


@pytest.mark.parametrize("complete", [False, True])
def test_retry_preserves_existing_trtexec_evidence_before_nvml(diagnostic, monkeypatch, complete):
    args, workload, sidecar = diagnostic
    directory = Path(args.output_dir)
    directory.mkdir(parents=True)
    write_json(Path(args.engine + ".json"), sidecar)
    if complete:
        assets = trtexec._verified_assets(args, workload)
        write_json(directory / "suite.json", {"status": "valid"})
    else:
        (directory / "partial.log").write_text("interrupted")
    original = {p.name: p.read_bytes() for p in directory.iterdir()}

    Path(args.engine).write_bytes(b"rebuilt engine")
    sidecar["engine_sha256"] = sha256_file(Path(args.engine))
    write_json(Path(args.engine + ".json"), sidecar)
    monkeypatch.setattr(trtexec, "NvmlSampler", lambda *_: pytest.fail("initialized NVML"))
    with pytest.raises(CompetitorError, match="not empty"):
        trtexec._run_suite(args, {"parameters": {}}, workload)
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == original
    if complete:
        _verify_trtexec_assets(
            directory, EvidenceSource(Path(CANONICAL_ROOT)), BASE, "720p", assets
        )


def test_concurrent_trtexec_cannot_claim_same_empty_directory(diagnostic):
    args, workload, sidecar = diagnostic
    directory = Path(args.output_dir)
    directory.mkdir(parents=True)
    write_json(Path(args.engine + ".json"), sidecar)
    with locked_directory(directory, wait=False), pytest.raises(BlockingIOError):
        trtexec._verified_assets(args, workload)
    assert not list(directory.iterdir())


@pytest.mark.parametrize(
    "fault",
    ["onnx", "engine", "workload_manifest", "asset_lock", "engine_manifest", "rehashed-sidecar"],
)
def test_publication_rechecks_archived_engine_without_weights(diagnostic, fault):
    args, workload, sidecar = diagnostic
    write_json(Path(args.engine + ".json"), sidecar)
    assets = trtexec._verified_assets(args, workload)
    directory = Path(args.output_dir)
    source = EvidenceSource(Path(CANONICAL_ROOT))
    Path("models").rename("not-archived")
    _verify_trtexec_assets(directory, source, BASE, "720p", assets)
    if fault == "rehashed-sidecar":
        sidecar["model_sha256"] = "0" * 64
        write_json(directory / "engine.json", sidecar)
        assets["engine_manifest"]["sha256"] = sha256_file(directory / "engine.json")
    else:
        assets[fault]["sha256"] = "0" * 64
    with pytest.raises(DiagnosticPublicationError):
        _verify_trtexec_assets(directory, source, BASE, "720p", assets)
