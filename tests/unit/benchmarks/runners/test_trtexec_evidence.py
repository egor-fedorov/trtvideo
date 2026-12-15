"""Verify model selection before GPU initialization and after copying diagnostics."""

import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import pytest

from benchmarks.scripts.contracts.benchmark import CompetitorError
from benchmarks.scripts.contracts.engine import EngineContractError
from benchmarks.scripts.report import publish_diagnostics
from benchmarks.scripts.report.publish_diagnostics import (
    CANONICAL_ROOT,
    TRTEXEC_WORKLOADS,
    DiagnosticPublicationError,
    EvidenceSource,
    _compact_trtexec,
    _verify_trtexec_assets,
)
from benchmarks.scripts.runners import trtexec
from benchmarks.scripts.runtime.io import sha256_file, write_json
from benchmarks.scripts.runtime.process import ProcessResult
from benchmarks.scripts.runtime.suite import SuiteRunner, compute_suite_statistics
from tests.unit.benchmarks.video_evidence import telemetry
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


@pytest.fixture
def archive(diagnostic, monkeypatch, request):
    """Produce the runner's actual JSON without requiring CUDA or waiting between runs."""
    args, _, sidecar = diagnostic
    write_json(Path(args.engine + ".json"), sidecar)
    implementations = Path(__file__).resolve().parents[4] / "benchmarks/implementations.json"
    args = trtexec.build_parser().parse_args(
        [
            "--manifest",
            args.manifest,
            "--implementations",
            str(implementations),
            "--variant",
            args.variant,
            "--engine",
            args.engine,
            "--onnx",
            args.onnx,
            "--output-dir",
            args.output_dir,
        ]
    )
    plan, workload = trtexec.build_plan(args)
    readings = iter(getattr(request, "param", [10, 10, 10]))

    def run(command, *, stdout_path, stderr_path):
        stdout_path.write_text(
            f"Throughput: {next(readings)} qps\n"
            "Latency: median = 1 ms, percentile(95%) = 2 ms\n"
            "GPU Compute Time: median = 1 ms, percentile(95%) = 2 ms\n"
        )
        stderr_path.touch()
        return ProcessResult(0, 0, 100_000_000_000)

    sampler = Mock()
    sampler.samples_relative_to.return_value = []
    image = {"id": "test", "repository_revision": "a" * 40, "source_dirty": "0"}
    nvml = telemetry(100) | {"temperature": {"peak_c": 65}, "power": {"power_cap_observed": False}}
    monkeypatch.setattr(trtexec, "_implementation_environment", lambda *_: {"image": image})
    monkeypatch.setattr(trtexec, "NvmlSampler", lambda *_: sampler)
    monkeypatch.setattr(trtexec, "summarize_samples", lambda *a, **k: nvml)
    monkeypatch.setattr(trtexec, "_run_trtexec", run)
    monkeypatch.setattr(trtexec, "SuiteRunner", partial(SuiteRunner, sleep=lambda _: None))
    suite, code = trtexec._run_suite(args, plan, workload)
    assert code == 0 and suite["publishable"]
    return Path(args.output_dir) / "suite.json", suite


def compact(contract_root=Path(".")):
    result, _ = _compact_trtexec(
        EvidenceSource(Path(CANONICAL_ROOT)), *TRTEXEC_WORKLOADS[0], contract_root
    )
    return result


def test_trtexec_publishes_only_statistics_recomputed_from_raw_qps(archive):
    path, suite = archive
    assert compact()["statistics"] == compute_suite_statistics([10.0] * 3)
    suite["statistics"]["median_fps"] = 999
    write_json(path, suite)
    with pytest.raises(DiagnosticPublicationError, match="statistics"):
        compact()


@pytest.mark.parametrize(
    "field,value",
    [
        ("values_fps", [10, 11, 10]),
        ("min_fps", 9),
        ("max_fps", 11),
        ("relative_spread", 0.1),
        ("relative_spread", False),
    ],
)
def test_trtexec_rejects_other_changed_statistics(archive, field, value):
    path, suite = archive
    suite["statistics"][field] = value
    write_json(path, suite)
    with pytest.raises(DiagnosticPublicationError, match="statistics"):
        compact()


@pytest.mark.parametrize("value", [0, -1, True, None, "10", float("inf"), float("nan")])
def test_trtexec_rejects_invalid_qps_even_if_copied_into_summary(archive, value):
    path, suite = archive
    row = suite["runs"][0]
    child = Path(row["manifest"])
    manifest = json.loads(child.read_bytes())
    row["throughput_qps"] = manifest["metrics"]["throughput_qps"] = value
    child.write_text(json.dumps(manifest))
    path.write_text(json.dumps(suite))
    with pytest.raises(DiagnosticPublicationError, match="throughput"):
        compact()


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "alias",
        "index",
        "order",
        "child-index",
        "child-path",
        "iterations",
        "qps",
    ],
)
def test_trtexec_rejects_mismatched_run_references(archive, fault):
    path, suite = archive
    first, second, _ = suite["runs"]
    child = Path(first["manifest"])
    manifest = json.loads(child.read_bytes())
    if fault == "duplicate":
        second["manifest"] = first["manifest"]
    elif fault == "alias":
        target = child.rename(child.with_name("alias.json"))
        child.symlink_to(target.name)
    elif fault == "index":
        first["index"] = True
    elif fault == "order":
        suite["runs"].reverse()
    elif fault == "child-index":
        manifest["run_index"] = 2
    elif fault == "child-path":
        manifest["artifacts"]["manifest"] = second["manifest"]
    elif fault == "iterations":
        manifest["metrics"]["processed_iterations"] = 999
    else:
        first["throughput_qps"] = 20
    write_json(child, manifest)
    write_json(path, suite)
    with pytest.raises(DiagnosticPublicationError, match="trtexec"):
        compact()


@pytest.mark.parametrize("archive", [[10, 10, 10], [99, 100, 104.1, 103, 103]], indirect=True)
def test_trtexec_replays_initial_spread_before_extra_runs(archive):
    path, suite = archive
    assert compact()["statistics"] == suite["statistics"]
    suite["runs"].pop()
    suite["statistics"] = compute_suite_statistics([r["throughput_qps"] for r in suite["runs"]])
    write_json(path, suite)
    with pytest.raises(DiagnosticPublicationError, match="Expected [35] trtexec runs"):
        compact()


@pytest.mark.parametrize("archive", [[99, 100, 104.1, 103, 103]], indirect=True)
@pytest.mark.parametrize(
    "values,reason",
    [
        ([100] * 5, "Expected 3 trtexec runs"),
        ([99, 100, 104.1, 103, 95], "Unstable trtexec suite"),
    ],
)
def test_trtexec_rejects_unjustified_or_still_unstable_extensions(archive, values, reason):
    path, suite = archive
    for row, value in zip(suite["runs"], values, strict=True):
        child = Path(row["manifest"])
        manifest = json.loads(child.read_bytes())
        manifest["metrics"]["throughput_qps"] = row["throughput_qps"] = value
        write_json(child, manifest)
    suite["statistics"] = compute_suite_statistics(values)
    write_json(path, suite)
    with pytest.raises(DiagnosticPublicationError, match=reason):
        compact()


def test_trtexec_cannot_shorten_the_policy_in_both_suite_and_runs(archive):
    path, suite = archive
    suite["parameters"]["initial_runs"] = 2
    suite["runs"].pop()
    for row in suite["runs"]:
        child = Path(row["manifest"])
        manifest = json.loads(child.read_bytes())
        manifest["parameters"] = suite["parameters"]
        write_json(child, manifest)
    suite["statistics"] = compute_suite_statistics([10] * 2)
    write_json(path, suite)
    with pytest.raises(DiagnosticPublicationError, match="initial_runs"):
        compact()


def test_trtexec_uses_measured_checkout_instead_of_exporter_sources(archive):
    root = Path("contracts")
    root.mkdir()
    Path("benchmarks").rename(root / "benchmarks")
    args = publish_diagnostics.build_parser().parse_args(
        ["--source-dir", str(CANONICAL_ROOT), "--contract-root", str(root)]
    )
    assert compact(args.contract_root)["publishable"]
    path = root / "benchmarks/workloads" / f"{BASE}.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(DiagnosticPublicationError, match="workload_manifest SHA256"):
        compact(args.contract_root)


def test_trtexec_hashes_the_same_json_bytes_it_parsed(archive, monkeypatch):
    path, suite = archive
    children = [Path(row["manifest"]) for row in suite["runs"]]
    digests = {p.resolve(): sha256_file(p) for p in (path, *children)}
    original = Path.read_bytes

    def replace_after_read(p):
        data = original(p)
        if p in digests:
            p.write_bytes(b"{}")
        return data

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    result = compact()
    assert result["suite"]["sha256"] == digests[path.resolve()]
    assert result["run_manifest_sha256"] == [digests[p.resolve()] for p in children]
