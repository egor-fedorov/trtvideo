from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import replace
from pathlib import Path

import onnx
import pytest

import trtvideo.compatibility.report as report_module
from trtvideo.compatibility.evidence import (
    CompatibilityEvidenceError,
    command_evidence,
    conformance_evidence,
    engine_evidence,
)
from trtvideo.compatibility.input import FIXTURE_CONTRACT_VERSION
from trtvideo.compatibility.media import MediaInspection, validate_media
from trtvideo.compatibility.report import CompatibilityRequest, generate_compatibility_report
from trtvideo.compatibility.workflow import WorkflowState, WorkflowStep
from trtvideo.diagnostics.doctor import CheckResult, DoctorReport
from trtvideo.models.export_conformance import EXPORT_PROBE_SHA256
from trtvideo.models.onnx_bundle import inspect_onnx_bundle
from trtvideo.models.onnx_preparation import read_preparation, record_preparation


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_engine(tmp_path: Path) -> tuple[Path, dict]:
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    sidecar = {
        "schema_version": 1,
        "engine_sha256": _sha(b"engine"),
        "model_sha256": "a" * 64,
        "tensorrt_version": "11.0.0",
        "precision": "fp16",
        "io_precision": "fp32",
        "input": {
            "name": "input",
            "shape": [1, 3, 720, 1280],
            "dtype": "DataType.FLOAT",
        },
        "output": {
            "name": "output",
            "shape": [1, 3, 1440, 2560],
            "dtype": "DataType.FLOAT",
        },
        "input_profile": None,
        "preprocess_version": "uint8_to_float_0_1",
        "postprocess_version": "float_0_1_to_uint8",
        "builder_optimization_level": 5,
        "builder_flags": [],
    }
    Path(f"{engine}.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return engine, sidecar


def _conformance(source: Path) -> dict:
    return {
        "document_type": "model-export-conformance",
        "schema_version": 2,
        "status": "valid",
        "export_contract": "spandrel-image-upscale-v2",
        "model": {
            "name": "example",
            "scale": 2,
            "source_sha256": _sha(source.read_bytes()),
            "source_size_bytes": source.stat().st_size,
        },
        "probe": {
            "version": "rgb-coordinate-pattern-v1",
            "input_shape": [1, 3, 16, 16],
            "output_shape": [1, 3, 32, 32],
            "input_sha256": EXPORT_PROBE_SHA256,
        },
        "comparison": {
            "reference": "pytorch-fp32",
            "candidate": "onnxruntime-cpu-fp32",
            "thresholds": {"max_abs": 0.0001, "rmse": 0.00001, "min_psnr_db": 80.0},
            "metrics": {
                "max_abs": 0.00001,
                "mean_abs": 0.000001,
                "rmse": 0.000001,
                "relative_l2": 0.000001,
                "psnr_db": 100.0,
            },
        },
        "tools": {
            "torch": "test",
            "onnx": "test",
            "onnxruntime": "test",
            "onnxscript": "test",
            "spandrel": "test",
        },
        "exports": [{"path": "model.onnx", "sha256": "c" * 64, "size_bytes": 10}],
    }


def _stream(*, width: int, height: int, frames: int, codec: str) -> dict:
    return {
        "codec_type": "video",
        "codec_name": codec,
        "width": width,
        "height": height,
        "pix_fmt": "yuv420p",
        "color_range": "tv",
        "color_space": "bt709",
        "color_transfer": "bt709",
        "color_primaries": "bt709",
        "avg_frame_rate": "24/1",
        "nb_read_frames": str(frames),
        "duration": str(frames / 24),
        "bit_rate": "4000000",
        "has_b_frames": 0,
    }


def _inspection(
    *,
    name: str,
    width: int,
    height: int,
    frames: int,
    codec: str,
    packets: bool,
) -> MediaInspection:
    return MediaInspection(
        identity={"name": name, "sha256": "d" * 64, "size_bytes": 100},
        probe={
            "streams": [
                _stream(width=width, height=height, frames=frames, codec=codec),
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "codec_tag_string": "mp4a",
                    "tags": {"language": "eng"},
                },
            ],
            "format": {"duration": str(frames / 24), "bit_rate": "4200000"},
            "chapters": [],
        },
        packets=(
            tuple(
                {"pts": index, "dts": index, "flags": "K_" if index == 0 else "__"}
                for index in range(frames)
            )
            if packets
            else ()
        ),
        decode_error=None,
    )


def test_engine_evidence_rejects_changed_engine(tmp_path: Path) -> None:
    engine, _sidecar = _write_engine(tmp_path)
    engine.write_bytes(b"changed")

    with pytest.raises(CompatibilityEvidenceError, match="hash does not match"):
        engine_evidence(engine)


@pytest.mark.parametrize(
    "changes",
    [
        {"model_color_domains": ["bt2020-pq"]},
        {"model_color_domains": ["sdr"]},
        {"preprocess_version": "declared_rgb_0_1", "postprocess_version": "declared_rgb_0_1"},
        {"model_color_domains": ["sdr"], "preprocess_version": "declared_rgb_0_1"},
        *(
            {
                "model_color_domains": domains,
                "preprocess_version": "declared_rgb_0_1",
                "postprocess_version": "declared_rgb_0_1",
            }
            for domains in ([], "sdr", ["sdr", "unknown"], None)
        ),
    ],
)
def test_engine_evidence_rejects_inconsistent_color_contract(tmp_path, changes):
    engine, sidecar = _write_engine(tmp_path)
    Path(f"{engine}.json").write_text(json.dumps(sidecar | changes), encoding="utf-8")
    with pytest.raises(CompatibilityEvidenceError):
        engine_evidence(engine)


def test_command_evidence_rejects_private_home_path(tmp_path: Path) -> None:
    commands = tmp_path / "commands.txt"
    commands.write_text("trtvideo --engine /home/alice/model.engine", encoding="utf-8")

    with pytest.raises(CompatibilityEvidenceError, match="user-home path"):
        command_evidence(commands)


def test_conformance_evidence_rejects_self_declared_thresholds(tmp_path: Path) -> None:
    source = tmp_path / "model.pth"
    source.write_bytes(b"weights")
    report = _conformance(source)
    report["comparison"]["thresholds"]["max_abs"] = 1.0
    report_path = tmp_path / "model.export-conformance.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(CompatibilityEvidenceError, match="thresholds are not canonical"):
        conformance_evidence(
            report_path,
            source_identity={
                "name": source.name,
                "sha256": _sha(source.read_bytes()),
                "size_bytes": source.stat().st_size,
            },
            expected_scale=2,
        )


def test_media_validation_binds_video_to_engine_contract(tmp_path: Path) -> None:
    engine, _sidecar = _write_engine(tmp_path)
    _summary, model = engine_evidence(engine)

    result = validate_media(
        _inspection(
            name="input.mp4",
            width=1280,
            height=720,
            frames=200,
            codec="h264",
            packets=False,
        ),
        _inspection(
            name="output.mp4",
            width=2560,
            height=1440,
            frames=120,
            codec="h264",
            packets=True,
        ),
        model=model,
        expected_frames=120,
    )

    assert result["valid"]
    assert result["output"]["pts_monotonic"]
    assert result["output"]["full_decode"]
    assert result["output"]["video"]["video_bitrate_bps"] == 4_000_000


@pytest.mark.parametrize(
    "average,grid,observed",
    [
        ("0/0", "24/1", "24"),
        ("24/1", "30/1", "24"),
        ("24000/1001", "24/1", "24000/1001"),
        ("0/0", "N/A", None),
    ],
)
def test_media_validation_uses_the_reported_frame_rate(tmp_path, average, grid, observed):
    engine, _ = _write_engine(tmp_path)
    _, model = engine_evidence(engine)
    source = _inspection(
        name="in.mp4", width=1280, height=720, frames=4, codec="h264", packets=False
    )
    output = _inspection(
        name="out.mp4", width=2560, height=1440, frames=4, codec="h264", packets=True
    )
    source.probe["streams"][0].update(avg_frame_rate="0/0", r_frame_rate="24/1")
    output.probe["streams"][0].update(avg_frame_rate=average, r_frame_rate=grid)
    result = validate_media(source, output, model=model, expected_frames=4)
    assert result["input"]["video"]["fps"] == "24"
    assert result["output"]["video"]["fps"] == observed
    assert result["valid"] is (observed == "24")


@pytest.mark.parametrize("tick", [True, 1.25])
def test_report_marks_non_integer_tick_invalid(tmp_path: Path, tick: object) -> None:
    engine, _ = _write_engine(tmp_path)
    _, model = engine_evidence(engine)
    source = _inspection(
        name="in.mp4", width=1280, height=720, frames=4, codec="h264", packets=False
    )
    output = _inspection(
        name="out.mp4", width=2560, height=1440, frames=4, codec="h264", packets=True
    )
    output.packets[1]["pts"] = tick
    result = validate_media(source, output, model=model, expected_frames=4)
    assert not result["output"]["pts_monotonic"]
    assert result["output"]["dts_monotonic"]
    assert result["errors"] == ["output video PTS are not strictly increasing"]


@pytest.mark.parametrize("side", ["input", "output"])
def test_full_range_format_cannot_claim_limited_range(tmp_path, side):
    engine, _ = _write_engine(tmp_path)
    _, model = engine_evidence(engine)
    source = _inspection(
        name="in.mp4", width=1280, height=720, frames=4, codec="h264", packets=False
    )
    output = _inspection(
        name="out.mp4", width=2560, height=1440, frames=4, codec="h264", packets=True
    )
    (source if side == "input" else output).probe["streams"][0]["pix_fmt"] = "yuvj420p"
    result = validate_media(source, output, model=model, expected_frames=4)
    assert not result["valid"]
    assert any("yuvj420p" in error for error in result["errors"])


def _export_entry(path: Path) -> dict:
    identity = inspect_onnx_bundle(path).identity()
    return {
        "path": path.name,
        "sha256": identity["graph_sha256"],
        "size_bytes": identity["graph_size_bytes"],
        "onnx_bundle": identity,
    }


def test_report_rejects_silently_removed_display_geometry(tmp_path):
    engine, _ = _write_engine(tmp_path)
    _, model = engine_evidence(engine)
    source = _inspection(
        name="in.mp4", width=1280, height=720, frames=4, codec="h264", packets=False
    )
    output = _inspection(
        name="out.mp4", width=2560, height=1440, frames=4, codec="h264", packets=True
    )
    source.probe["streams"][0].update(sample_aspect_ratio="4:3", tags={"rotate": "90"})
    result = validate_media(source, output, model=model, expected_frames=4)
    assert not result["valid"]
    assert "output display geometry differs from input" in result["errors"]


@pytest.fixture
def checkpoint_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_weighted_onnx,
) -> CompatibilityRequest:
    source = tmp_path / "model.pth"
    source.write_bytes(b"weights")
    conformance_path = tmp_path / "model.export-conformance.json"
    selected = _export_entry(make_weighted_onnx(tmp_path / "selected.onnx"))
    other = _export_entry(make_weighted_onnx(tmp_path / "other.onnx", weight=0.25))
    conformance = _conformance(source)
    conformance["exports"] = [other, selected]
    conformance["model"]["scale"] = 1
    conformance["probe"]["output_shape"] = conformance["probe"]["input_shape"]
    conformance_path.write_text(json.dumps(conformance), encoding="utf-8")
    engine, sidecar = _write_engine(tmp_path)
    sidecar["input"]["shape"] = sidecar["output"]["shape"] = [1, 3, 64, 64]
    sidecar.update(model_sha256=selected["sha256"], onnx_bundle=selected["onnx_bundle"])
    Path(f"{engine}.json").write_text(json.dumps(sidecar), encoding="utf-8")
    commands = tmp_path / "commands.txt"
    commands.write_text(
        "export-onnx models/model.pth --output_dir models/onnx\n"
        "trtvideo --engine models/model.engine --input videos/input.mp4",
        encoding="utf-8",
    )
    input_video = tmp_path / "input.mp4"
    output_video = tmp_path / "output.mp4"
    input_video.write_bytes(b"input")
    output_video.write_bytes(b"output")
    input_manifest = tmp_path / "input.json"
    input_manifest.write_text(
        json.dumps(
            {
                "document_type": "trtvideo-compatibility-input",
                "schema_version": 1,
                "fixture_contract": FIXTURE_CONTRACT_VERSION,
                "source_kind": "user-supplied",
                "source": {
                    "name": "source.mp4",
                    "sha256": "f" * 64,
                    "size_bytes": 200,
                },
                "output": {
                    "name": "input.mp4",
                    "sha256": _sha(b"input"),
                    "size_bytes": len(b"input"),
                },
                "observed": {
                    "width": 64,
                    "height": 64,
                    "frames": 120,
                    "fps": "24/1",
                    "audio_streams": 1,
                    "duration_sec": 5.0,
                    "timestamps": "strictly_monotonic",
                    "full_decode": True,
                },
            }
        ),
        encoding="utf-8",
    )
    input_inspection = _inspection(
        name="input.mp4",
        width=64,
        height=64,
        frames=200,
        codec="h264",
        packets=False,
    )
    output_inspection = _inspection(
        name="output.mp4",
        width=64,
        height=64,
        frames=120,
        codec="h264",
        packets=True,
    )
    input_inspection.identity.update(sha256=_sha(b"input"), size_bytes=5)
    output_inspection.identity.update(sha256=_sha(b"output"), size_bytes=6)
    monkeypatch.setattr(
        report_module,
        "inspect_media",
        lambda path, **_kwargs: input_inspection if path == input_video else output_inspection,
    )
    output_dir = tmp_path / "report"

    def fake_doctor(*, disk_path: Path, **_kwargs) -> DoctorReport:
        assert disk_path == output_dir
        assert disk_path.is_dir()
        return DoctorReport(
            checks=(
                CheckResult("GPU", True, "Test GPU"),
                CheckResult("Disk", True, "10.00 GiB free of 20.00 GiB at /private/path"),
            )
        )

    monkeypatch.setattr(report_module, "run_doctor", fake_doctor)
    monkeypatch.setenv("TRTVIDEO_BUILD_REVISION", "e" * 40)
    monkeypatch.setenv("TRTVIDEO_BUILD_DIRTY", "0")
    monkeypatch.setenv("TRTVIDEO_BASE_IMAGE", "nvcr.io/nvidia/tensorrt:test")

    return CompatibilityRequest(
        model_name="2xExample",
        model_source="https://example.test/model",
        model_license="MIT",
        source_format="checkpoint",
        source_artifact=source,
        engine=engine,
        input_video=input_video,
        output_video=output_video,
        expected_frames=120,
        commands_file=commands,
        export_conformance=conformance_path,
        image_reference="ghcr.io/example/trtvideo:test",
        gpu_id=0,
        output_dir=output_dir,
        input_manifest=input_manifest,
    )


def test_generate_report_writes_sanitized_json_and_markdown(tmp_path, checkpoint_request):
    report = generate_compatibility_report(checkpoint_request)
    assert report["status"] == "valid"
    assert report["smoke_evidence"] == "manual"
    assert report["source_engine_binding"] == {"build": "direct", "matched_export": "selected.onnx"}
    json_text = report["written_files"]["json"].read_text(encoding="utf-8")
    markdown = report["written_files"]["markdown"].read_text(encoding="utf-8")
    assert str(tmp_path) not in json_text
    assert "/private/path" not in json_text
    assert "2xExample" in markdown
    assert "community-reported" in markdown
    assert report["input_preparation"]["prepared_input"]["sha256"] == _sha(b"input")


@pytest.mark.parametrize(
    "field",
    [
        "source_artifact",
        "engine",
        "input_video",
        "output_video",
        "commands_file",
        "export_conformance",
        "input_manifest",
        "workflow_state",
    ],
)
def test_report_never_replaces_explicit_inputs(checkpoint_request, field):
    root = checkpoint_request.output_dir
    root.mkdir()
    report = root / "model-compatibility-report.json"
    issue = root / "model-compatibility-issue.md"
    report.write_bytes(b"previous json")
    issue.write_bytes(b"previous markdown")
    source = issue if field == "commands_file" else report
    request = replace(checkpoint_request, **{field: source})

    with pytest.raises(CompatibilityEvidenceError, match="destination"):
        generate_compatibility_report(request)
    assert report.read_bytes() == b"previous json"
    assert issue.read_bytes() == b"previous markdown"


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_report_protects_linked_engine_sidecar(checkpoint_request, kind):
    root = checkpoint_request.output_dir
    root.mkdir()
    issue = root / "model-compatibility-issue.md"
    sidecar = Path(f"{checkpoint_request.engine}.json")
    if kind == "symlink":
        issue.symlink_to(sidecar)
    else:
        issue.hardlink_to(sidecar)

    with pytest.raises(CompatibilityEvidenceError, match="destination"):
        generate_compatibility_report(checkpoint_request)
    assert issue.samefile(sidecar)
    assert not (root / "model-compatibility-report.json").exists()


def test_report_protects_external_onnx_weights_even_on_invalid_report(
    tmp_path, checkpoint_request, make_weighted_onnx
):
    graph = make_weighted_onnx(tmp_path / "external.onnx", external=True)
    request = replace(
        checkpoint_request, source_format="onnx", source_artifact=graph, export_conformance=None
    )
    request.output_dir.mkdir()
    report = request.output_dir / "model-compatibility-report.json"
    weights = tmp_path / "weights.bin"
    report.hardlink_to(weights)

    with pytest.raises(CompatibilityEvidenceError, match="destination"):
        generate_compatibility_report(request)
    assert report.samefile(weights)


@pytest.mark.parametrize(
    "filename", ["model-compatibility-report.json", "model-compatibility-issue.md"]
)
@pytest.mark.parametrize("route", ["onnx", "checkpoint", "bad-engine", "bad-conformance"])
def test_report_preserves_declared_weights_before_validation(
    tmp_path, checkpoint_request, make_weighted_onnx, filename, route
):
    root = checkpoint_request.output_dir
    root.mkdir()
    graph = make_weighted_onnx(tmp_path / "other.onnx", external=True)
    weights = root / filename
    (tmp_path / "weights.bin").rename(weights)
    model = onnx.load(graph, load_external_data=False)
    gain = model.graph.initializer[0]
    next(item for item in gain.external_data if item.key == "location").value = f"report/{filename}"
    second = model.graph.initializer.add()
    second.CopyFrom(gain)
    second.name = "second"
    next(item for item in second.external_data if item.key == "location").value = "second.bin"
    graph.write_bytes(model.SerializeToString())
    other = tmp_path / "second.bin"
    other.write_bytes(b"data")
    request = checkpoint_request
    if route == "onnx":
        request = replace(
            request, source_format="onnx", source_artifact=graph, export_conformance=None
        )
        other.unlink()
    else:
        # All exports need protection, even though the engine uses selected.onnx.
        path = request.export_conformance
        evidence = json.loads(path.read_text())
        evidence["exports"][0] = _export_entry(graph)
        if route == "bad-conformance":
            evidence["status"] = "invalid"
        path.write_text(json.dumps(evidence))
        if route == "bad-engine":
            request.engine.unlink()

    before = weights.read_bytes()
    with pytest.raises(CompatibilityEvidenceError, match="destination"):
        generate_compatibility_report(request)
    assert weights.read_bytes() == before
    assert list(root.iterdir()) == [weights]

    if route == "onnx":
        weights.rename(tmp_path / "original.bin")
        # A missing declared weight must not be silently created as a report either.
        with pytest.raises(CompatibilityEvidenceError, match="destination"):
            generate_compatibility_report(request)
        assert not weights.exists()


def test_unreadable_graph_allows_fresh_diagnostics_but_not_overwriting(
    checkpoint_request, tmp_path
):
    graph = tmp_path / "broken.onnx"
    graph.write_bytes(b"not an ONNX graph")
    request = replace(
        checkpoint_request, source_format="onnx", source_artifact=graph, export_conformance=None
    )
    result = generate_compatibility_report(request)
    assert result["status"] == "invalid"
    report = result["written_files"]["json"]
    report.write_bytes(b"previous contents")
    with pytest.raises(CompatibilityEvidenceError, match="destination"):
        generate_compatibility_report(request)
    assert report.read_bytes() == b"previous contents"


@pytest.mark.parametrize("previous", [True, False])
def test_report_rolls_back_both_files_on_second_replace_failure(
    checkpoint_request, monkeypatch, previous
):
    root = checkpoint_request.output_dir
    root.mkdir()
    report = root / "model-compatibility-report.json"
    issue = root / "model-compatibility-issue.md"
    if previous:
        report.write_bytes(b"previous json")
        issue.write_bytes(b"previous markdown")
    replace_file = os.replace

    def fail_issue(source, destination):
        if destination == issue:
            assert json.loads(report.read_text())["status"] == "valid"
            raise OSError("issue publication failed")
        replace_file(source, destination)

    monkeypatch.setattr(os, "replace", fail_issue)
    with pytest.raises(OSError, match="issue publication failed"):
        generate_compatibility_report(checkpoint_request)
    if previous:
        assert report.read_bytes() == b"previous json"
        assert issue.read_bytes() == b"previous markdown"
    else:
        assert not report.exists()
        assert not issue.exists()
    assert not list(root.glob(".trtvideo-stage-*"))


@pytest.mark.parametrize("kind", ["direct", "hardlink", "symlink"])
def test_1x_report_requires_distinct_files(checkpoint_request, tmp_path, kind):
    source = checkpoint_request.input_video
    alias = tmp_path / "alias.mp4"
    if kind == "direct":
        alias = source
    elif kind == "hardlink":
        alias.hardlink_to(source)
    else:
        alias.symlink_to(source)
    result = generate_compatibility_report(replace(checkpoint_request, output_video=alias))
    assert result["status"] == "invalid"
    assert "different files" in result["media"]["errors"][0]
    assert result["written_files"]["markdown"].is_file()


def test_identical_1x_files_are_flagged_for_review(checkpoint_request):
    checkpoint_request.output_video.write_bytes(checkpoint_request.input_video.read_bytes())
    output = report_module.inspect_media(checkpoint_request.output_video)
    output.identity.update(sha256=_sha(b"input"), size_bytes=5)
    report = generate_compatibility_report(checkpoint_request)
    assert report["status"] == "valid"
    assert "identical SHA256" in report["written_files"]["markdown"].read_text()


@pytest.mark.parametrize(
    "image",
    ["trtvideo", "trtvideo:latest", "host:5000/org/name", "org/name:main", "img@sha256:bad"],
)
def test_floating_or_invalid_image_reference_cannot_qualify(checkpoint_request, image):
    report = generate_compatibility_report(replace(checkpoint_request, image_reference=image))
    assert report["status"] == "invalid"
    assert any("Image" in error for error in report["errors"])


@pytest.fixture
def workflow_request(checkpoint_request, tmp_path):
    request = replace(
        checkpoint_request,
        image_reference="host:5000/org/name@sha256:" + "1" * 64,
        workflow_state=tmp_path / "compatibility.state.json",
    )
    state = WorkflowState(request.workflow_state, {}, [])
    for key, path in (
        ("input", request.input_video),
        ("engine", request.engine),
        ("smoke", request.output_video),
    ):
        state.complete(WorkflowStep(key, key, (key,), outputs=(path,)), tmp_path)
    return request


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize(("field", "value"), [("sha256", "0" * 64), ("size_bytes", 0)])
def test_workflow_smoke_evidence_requires_corresponding_journal_artifacts(
    workflow_request, tmp_path, index, field, value
):
    request = workflow_request
    result = generate_compatibility_report(request)
    assert result["status"] == "valid"
    assert result["smoke_evidence"] == "compatibility-check"
    assert not result["warnings"]
    media = result["media"]
    assert str(tmp_path) not in result["written_files"]["markdown"].read_text()
    journal = json.loads(request.workflow_state.read_text())
    journal["completed_steps"][index]["artifacts"][0][field] = value
    request.workflow_state.write_text(json.dumps(journal))
    result = generate_compatibility_report(request)
    assert result["status"] == "invalid"
    assert result["smoke_evidence"] == "unverified"
    assert result["media"] == media
    assert len(result["errors"]) == 1
    assert "Workflow evidence" in result["errors"][0]
    assert "Smoke-test output validation" not in result["errors"][0]


@pytest.mark.parametrize("relative", ["workflow_state", "engine", "normalized"])
def test_journal_matches_equivalent_paths(workflow_request, tmp_path, monkeypatch, relative):
    monkeypatch.chdir(tmp_path)
    if relative == "normalized":
        (tmp_path / "sub").mkdir()
        engine = tmp_path / "sub" / ".." / workflow_request.engine.name
        request = replace(workflow_request, engine=engine)
    else:
        path = getattr(workflow_request, relative).relative_to(tmp_path)
        request = replace(workflow_request, **{relative: path})
    result = generate_compatibility_report(request)
    assert result["status"] == "valid"
    assert result["smoke_evidence"] == "compatibility-check"


def test_journal_records_resolved_paths_with_mixed_workspace_roots(
    checkpoint_request, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    state = WorkflowState(tmp_path / "compatibility.state.json", {}, [])
    output = checkpoint_request.output_video
    alias = tmp_path / "link.mp4"
    alias.symlink_to(output)
    state.complete(WorkflowStep("smoke", "smoke", ("smoke",), outputs=(alias,)), Path("."))
    assert state.completed[0]["artifacts"][0]["path"] == output.name


def test_journal_rejects_artifact_link_outside_workspace(workflow_request, tmp_path_factory):
    output = workflow_request.output_video
    outside = tmp_path_factory.mktemp("outside") / output.name
    output.rename(outside)
    output.symlink_to(outside)

    result = generate_compatibility_report(workflow_request)
    assert result["status"] == "invalid"
    assert result["smoke_evidence"] == "unverified"
    assert result["media"]["valid"]
    assert str(outside) not in result["written_files"]["json"].read_text()


@pytest.mark.parametrize(
    ("context", "differences"),
    [
        ({"image": {"revision": "e" * 40}, "parameters": {"gpu_id": 0}}, []),
        ({"image": {"reference": "unknown"}, "parameters": None}, []),
        ({"image": {"revision": []}, "parameters": {"gpu_id": True}}, []),
        ({"image": {"revision": "a" * 40}}, ["revision"]),
        ({"image": {"reference": "trtvideo:v9.9.9"}}, ["image reference"]),
        ({"parameters": {"gpu_id": 7}}, ["GPU index"]),
        (
            {
                "image": {"revision": "a" * 40, "reference": "/private/build"},
                "parameters": {"gpu_id": 7},
                "gpu": {"uuid": "GPU-private"},
            },
            ["revision", "image reference", "GPU index"],
        ),
    ],
)
def test_journal_environment_drift_is_advisory_and_private(workflow_request, context, differences):
    state = workflow_request.workflow_state
    journal = json.loads(state.read_text())
    journal["context"] = context
    state.write_text(json.dumps(journal))
    report = generate_compatibility_report(workflow_request)
    assert report["status"] == "valid"
    assert report["smoke_evidence"] == "compatibility-check"
    assert bool(report["warnings"]) == bool(differences)
    for path in report["written_files"].values():
        document = path.read_text()
        for field in differences:
            assert any(field in warning and warning in document for warning in report["warnings"])
        for private in ("/private/build", "GPU-private", "trtvideo:v9.9.9", "a" * 40):
            assert private not in document


def test_same_shape_onnx_with_wrong_engine_is_invalid_even_in_legacy_report(
    tmp_path, checkpoint_request
):
    path = Path(f"{checkpoint_request.engine}.json")
    manifest = json.loads(path.read_text())
    manifest.pop("onnx_bundle")
    path.write_text(json.dumps(manifest))
    request = replace(
        checkpoint_request,
        source_format="onnx",
        export_conformance=None,
        source_artifact=tmp_path / "selected.onnx",
    )
    assert generate_compatibility_report(request)["status"] == "valid"
    wrong = generate_compatibility_report(replace(request, source_artifact=tmp_path / "other.onnx"))
    assert wrong["status"] == "invalid"
    assert any("Cannot link the supplied ONNX" in e for e in wrong["errors"])
    assert wrong["source_engine_binding"] is None


def test_external_onnx_requires_matching_weights_not_just_matching_graph(
    tmp_path, checkpoint_request, make_weighted_onnx
):
    model = make_weighted_onnx(tmp_path / "external.onnx", external=True)
    request = replace(
        checkpoint_request, source_format="onnx", source_artifact=model, export_conformance=None
    )
    path = Path(f"{request.engine}.json")
    manifest = json.loads(path.read_text())
    bundle = inspect_onnx_bundle(model).identity()
    manifest.update(onnx_bundle=bundle, model_sha256=bundle["graph_sha256"])
    path.write_text(json.dumps(manifest))
    assert generate_compatibility_report(request)["status"] == "valid"
    (tmp_path / "weights.bin").write_bytes(struct.pack("<f", 0.75))
    assert generate_compatibility_report(request)["status"] == "invalid"
    manifest.pop("onnx_bundle")
    path.write_text(json.dumps(manifest))
    assert generate_compatibility_report(request)["status"] == "invalid"


def test_prepared_checkpoint_and_manual_onnx_require_the_matching_export(
    tmp_path, checkpoint_request, make_weighted_onnx
):
    original = tmp_path / "selected.onnx"
    prepared = tmp_path / "prepared.onnx"
    before = inspect_onnx_bundle(original).identity()
    with record_preparation(
        original, before, prepared, width=64, height=64, scale=1, precision="fp32"
    ) as staged:
        make_weighted_onnx(staged, external=True)  # Same weights, different serialization.
    after = inspect_onnx_bundle(prepared).identity()
    path = Path(f"{checkpoint_request.engine}.json")
    manifest = json.loads(path.read_text())
    manifest.update(
        model_sha256=after["graph_sha256"],
        onnx_bundle=after,
        onnx_preparation=read_preparation(prepared, after),
    )
    path.write_text(json.dumps(manifest))
    onnx_request = replace(
        checkpoint_request, source_format="onnx", source_artifact=original, export_conformance=None
    )
    for request in (checkpoint_request, onnx_request):
        result = generate_compatibility_report(request)
        assert result["status"] == "valid"
        assert result["source_engine_binding"]["build"] == "prepared"

    # Same checkpoint and passing conformance metrics, but only its other export is listed.
    conformance_path = checkpoint_request.export_conformance
    conformance = json.loads(conformance_path.read_text())
    conformance["exports"] = conformance["exports"][:1]
    conformance_path.write_text(json.dumps(conformance))
    assert generate_compatibility_report(checkpoint_request)["status"] == "invalid"
    manifest.pop("onnx_preparation")
    path.write_text(json.dumps(manifest))
    assert generate_compatibility_report(onnx_request)["status"] == "invalid"


@pytest.mark.parametrize("keep_graph", [True, False])
def test_historical_checkpoint_and_engine_require_proof_of_single_file_export(
    tmp_path, checkpoint_request, keep_graph
):
    path = Path(f"{checkpoint_request.engine}.json")
    manifest = json.loads(path.read_text())
    manifest.pop("onnx_bundle")
    path.write_text(json.dumps(manifest))
    conformance_path = checkpoint_request.export_conformance
    conformance = json.loads(conformance_path.read_text())
    for entry in conformance["exports"]:
        entry.pop("onnx_bundle")
    conformance_path.write_text(json.dumps(conformance))
    if not keep_graph:
        (tmp_path / "selected.onnx").unlink()
    result = generate_compatibility_report(checkpoint_request)
    assert result["status"] == ("valid" if keep_graph else "invalid")


def test_malformed_new_identity_cannot_downgrade_to_legacy(tmp_path, checkpoint_request):
    path = Path(f"{checkpoint_request.engine}.json")
    manifest = json.loads(path.read_text())
    manifest["onnx_bundle"]["bundle_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    result = generate_compatibility_report(checkpoint_request)
    assert result["status"] == "invalid"
    assert any("digest does not match" in e for e in result["errors"])
