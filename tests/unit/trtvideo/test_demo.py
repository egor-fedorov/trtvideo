import json
import sys
from pathlib import Path

import pytest

from trtvideo.artifacts import locked_directory, sha256_file
from trtvideo.cli.demo import build_parser
from trtvideo.demo import DemoError
from trtvideo.demo import workflow as demo_workflow
from trtvideo.demo.config import (
    DEMO_AUDIO_BITRATE_KBPS,
    DEMO_AUDIO_CHANNELS,
    DEMO_AUDIO_SAMPLE_RATE_HZ,
    DEMO_FRAMES,
    MODEL_SHA256,
    MODEL_URL,
    VIDEO_SHA256,
    VIDEO_START_SECONDS,
    VIDEO_URL,
    DemoPaths,
    DemoVideoContract,
)
from trtvideo.demo.media import (
    build_demo_input_command,
    summarize_demo_chroma,
    validate_demo_color_preservation,
    validate_demo_probe,
)
from trtvideo.demo.workflow import process_command
from trtvideo.runtime.build_device import BuildDevice


def test_corrupt_cached_onnx_is_a_cache_miss(tmp_path):
    graph = tmp_path / "corrupt.onnx"
    graph.write_bytes(b"\xff\xff\xff")
    assert not demo_workflow._valid_onnx(graph, fp16=False)


@pytest.mark.parametrize(
    "module", ["tensorrt", "PyNvVideoCodec", "cuda.bindings", "cvcuda", "onnxconverter_common"]
)
def test_missing_demo_runtime_fails_before_download(tmp_path, monkeypatch, capsys, module):
    from trtvideo.cli import demo

    def find_spec(name):
        if name == module == "cuda.bindings":
            raise ModuleNotFoundError("No module named 'cuda'")
        return None if name == module else object()

    monkeypatch.delenv("TRTVIDEO_IMAGE_VARIANT", raising=False)
    monkeypatch.setattr(demo, "missing_export_modules", lambda: [])
    monkeypatch.setattr(demo, "find_spec", find_spec)
    monkeypatch.setattr(demo_workflow, "run_demo", lambda *a, **k: pytest.fail("download"))
    assert demo.main(["--root", str(tmp_path / "demo")]) == 2
    error = capsys.readouterr().err
    assert "trtvideo[demo]" in error and "Traceback" not in error
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "change", ["source", "receipt", "output", "converter", "scale", "truncated", "force", "failed"]
)
def test_demo_recovers_its_own_fp16_cache(tmp_path, monkeypatch, change):
    import onnx
    from onnx import TensorProto, helper

    from trtvideo.models import onnx_preparation
    from trtvideo.models.onnx_bundle import inspect_onnx_bundle

    paths = DemoPaths.under(tmp_path)
    paths.onnx_dir.mkdir(parents=True)

    def graph(path, *, fp16=False, value=1.0):
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 720, 1280])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 1440, 2560])
        dtype = TensorProto.FLOAT16 if fp16 else TensorProto.FLOAT
        scale = helper.make_tensor("scale", TensorProto.FLOAT, [4], [1, 1, 2, 2])
        unused = helper.make_tensor("unused", dtype, [1], [value])
        resize = helper.make_node("Resize", ["x", "", "scale"], ["y"], mode="nearest")
        model = helper.make_model(helper.make_graph([resize], "test", [x], [y], [scale, unused]))
        contract = demo_workflow.EXPORT_CONTRACT_METADATA_VALUE
        layout = demo_workflow.PIXEL_UNSHUFFLE_EXPORT_METADATA_VALUE
        helper.set_model_props(
            model,
            {
                demo_workflow.EXPORT_CONTRACT_METADATA_KEY: contract,
                demo_workflow.EXPORT_SCALE_METADATA_KEY: "2",
                demo_workflow.PIXEL_UNSHUFFLE_EXPORT_METADATA_KEY: layout,
            },
        )
        onnx.save(model, path)

    graph(paths.fp32_onnx)
    monkeypatch.setattr(onnx_preparation, "version", lambda _: "1.0")
    monkeypatch.setattr(demo_workflow, "_valid_export_conformance", lambda _: True)
    conversions = []

    def convert(command):
        if command[2] == "trtvideo.cli.export_onnx":
            assert change == "force"
            return
        assert command[2] == "trtvideo.cli.prepare_onnx"
        out = Path(command[command.index("--output-dir") + 1])
        assert out != paths.onnx_dir
        identity = inspect_onnx_bundle(paths.fp32_onnx).identity()
        conversions.append(identity)
        with onnx_preparation.record_preparation(
            paths.fp32_onnx,
            identity,
            out / paths.fp16_onnx.name,
            width=1280,
            height=720,
            scale=2,
            precision="fp16",
        ) as staged:
            graph(staged, fp16=True)
        if change == "failed" and len(conversions) == 2:
            (out / paths.fp16_onnx.name).write_bytes(b"partial")

    monkeypatch.setattr(demo_workflow, "_run", convert)
    demo_workflow._prepare_model(paths, force=False)
    demo_workflow._prepare_model(paths, force=False)
    assert len(conversions) == 1
    receipt = onnx_preparation.preparation_path(paths.fp16_onnx)
    if change == "source":
        graph(paths.fp32_onnx, value=0.25)
    elif change == "receipt":
        receipt.unlink()
    elif change == "output":
        graph(paths.fp16_onnx, fp16=True, value=0.25)
    elif change == "converter":
        old = json.loads(receipt.read_text())
        old["converter"]["policy_version"] = 2
        receipt.write_text(json.dumps(old))
    elif change == "scale":
        receipt.write_text(json.dumps({**json.loads(receipt.read_text()), "scale": 1}))
    else:
        paths.fp16_onnx.write_bytes(paths.fp16_onnx.read_bytes()[:7])
    if change == "failed":
        before = {p: p.read_bytes() for p in paths.onnx_dir.iterdir()}
        with pytest.raises(DemoError, match="failed validation"):
            demo_workflow._prepare_model(paths, force=False)
        assert {p: p.read_bytes() for p in paths.onnx_dir.iterdir()} == before
        return
    demo_workflow._prepare_model(paths, force=change == "force")
    assert demo_workflow._valid_fp16_cache(paths)
    demo_workflow._prepare_model(paths, force=False)
    assert len(conversions) == 2
    assert (conversions[0] != conversions[1]) is (change == "source")


def test_demo_publishes_only_validated_output_and_matching_report(tmp_path, monkeypatch):
    paths = DemoPaths.under(tmp_path)
    for path in (
        paths.weights,
        paths.source_video,
        paths.fp16_onnx,
        paths.export_conformance,
        paths.engine,
        paths.input_video,
        paths.input_manifest,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    for fn in ("download_weights", "download_video", "_prepare_model", "_build_engine"):
        monkeypatch.setattr(demo_workflow, fn, lambda *args, **kwargs: None)
    observation = {"chroma": {}}
    monkeypatch.setattr(demo_workflow, "_prepare_input", lambda *a, **k: observation)
    monkeypatch.setattr(demo_workflow, "validate_demo_video", lambda *a: observation)
    monkeypatch.setattr(demo_workflow, "validate_demo_color_preservation", lambda *a: {})
    data = b"valid"
    monkeypatch.setattr(
        demo_workflow, "_run_process", lambda p, **kw: p.output_video.write_bytes(data)
    )
    demo_workflow.run_demo(tmp_path, gpu_id=0, force=False)
    previous = paths.report.read_bytes()
    assert json.loads(previous)["assets"]["output"] == {
        "sha256": sha256_file(paths.output_video),
        "path": "output/demo_1440p.mp4",
        "size_bytes": len(data),
    }

    def reject(*args):
        raise DemoError("color mismatch")

    data = b"invalid"
    monkeypatch.setattr(demo_workflow, "validate_demo_color_preservation", reject)
    with pytest.raises(DemoError, match="color mismatch"):
        demo_workflow.run_demo(tmp_path, gpu_id=0, force=False)
    assert paths.output_video.read_bytes() == b"valid"
    assert paths.report.read_bytes() == previous


def test_concurrent_demo_fails_before_touching_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(demo_workflow, "_run_demo", lambda *a, **k: pytest.fail("touched cache"))
    with locked_directory(tmp_path), pytest.raises(BlockingIOError, match="Another process"):
        demo_workflow.run_demo(tmp_path, gpu_id=0, force=True)
    assert list(tmp_path.iterdir()) == []


def test_failed_demo_transcode_preserves_cached_clip_and_receipt(tmp_path, monkeypatch):
    paths = DemoPaths.under(tmp_path)
    paths.input_video.parent.mkdir(parents=True)
    paths.input_video.write_bytes(b"previous")
    demo_workflow._write_input_manifest(paths)

    def fail(command):
        Path(command[-1]).write_bytes(b"partial")
        raise DemoError("ffmpeg failed")

    monkeypatch.setattr(demo_workflow, "_run", fail)
    with pytest.raises(DemoError, match="ffmpeg failed"):
        demo_workflow._prepare_input(paths, force=True)
    assert demo_workflow._valid_input_cache(paths)
    assert not list(paths.input_video.parent.glob(".trtvideo-*"))


def _valid_probe() -> tuple[dict, list[dict]]:
    probe = {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 2560,
                "height": 1440,
                "pix_fmt": "yuv420p",
                "color_range": "tv",
                "color_space": "bt709",
                "color_transfer": "bt709",
                "color_primaries": "bt709",
                "has_b_frames": 0,
                "avg_frame_rate": "24/1",
                "nb_read_frames": str(DEMO_FRAMES),
            },
            {
                "codec_type": "audio",
            },
        ],
    }
    packets = [
        {"pts": index, "dts": index, "flags": "K__" if index == 0 else "___"}
        for index in range(DEMO_FRAMES)
    ]
    return probe, packets


def test_demo_uses_pinned_immutable_model_source() -> None:
    assert "/releases/download/v0.2.1/" in MODEL_URL
    assert len(MODEL_SHA256) == 64


def test_demo_uses_pinned_cc_by_sa_live_action_source() -> None:
    assert "upload.wikimedia.org" in VIDEO_URL
    assert "Jacqueville_beach" in VIDEO_URL
    assert len(VIDEO_SHA256) == 64


def test_demo_paths_stay_under_cache_root(tmp_path: Path) -> None:
    paths = DemoPaths.under(tmp_path)

    assert paths.weights == tmp_path / "models" / "RealESRGAN_x2plus.pth"
    assert paths.export_conformance == (
        tmp_path / "models" / "onnx" / "realesrgan_x2plus.export-conformance.json"
    )
    assert paths.output_video == tmp_path / "output" / "demo_1440p.mp4"
    assert paths.source_video == tmp_path / "sources" / "Jacqueville-beach-2026.webm"
    assert paths.input_manifest == tmp_path / "videos" / "demo_720p.input.json"
    assert paths.report == tmp_path / "demo-result.json"


def test_demo_input_cache_is_bound_to_source_and_prepared_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = DemoPaths.under(tmp_path)
    paths.input_video.parent.mkdir(parents=True)
    paths.input_video.write_bytes(b"prepared video")
    demo_workflow._write_input_manifest(paths)

    assert demo_workflow._valid_input_cache(paths)

    paths.input_video.write_bytes(b"changed video")
    assert not demo_workflow._valid_input_cache(paths)

    paths.input_video.write_bytes(b"prepared video")
    monkeypatch.setattr(demo_workflow, "VIDEO_SHA256", "0" * 64)
    assert not demo_workflow._valid_input_cache(paths)


def test_demo_input_is_deterministic_live_action_excerpt(tmp_path: Path) -> None:
    paths = DemoPaths.under(tmp_path)
    command = build_demo_input_command(paths)

    assert "testsrc2=size=1280x720:rate=24:duration=1" not in command
    assert str(paths.source_video) in command
    assert command[command.index("-ss") + 1] == str(VIDEO_START_SECONDS)
    assert command[command.index("-frames:v") + 1] == "120"
    video_filter = command[command.index("-vf") + 1]
    assert video_filter.startswith("fps=fps=24/1:round=near,scale=1280:720:flags=lanczos")
    assert "setparams=range=limited" in video_filter
    assert command.count("-map") == 2
    assert "0:a:0" in command
    assert command[command.index("-b:a") + 1] == f"{DEMO_AUDIO_BITRATE_KBPS}k"
    assert command[command.index("-ac") + 1] == str(DEMO_AUDIO_CHANNELS)
    assert command[command.index("-ar") + 1] == str(DEMO_AUDIO_SAMPLE_RATE_HZ)
    assert "-attach" not in command
    assert "sine=" not in " ".join(command)
    assert command[command.index("-movflags") + 1] == "+faststart"
    assert any(value.startswith("copyright=CC-BY-SA-4.0") for value in command)
    assert command[-1].endswith("demo_720p.mp4")


def test_demo_process_uses_explicit_engine(tmp_path: Path) -> None:
    command = process_command(DemoPaths.under(tmp_path), gpu_id=2)

    assert command[:3] == [sys.executable, "-m", "trtvideo.cli.process"]
    assert "--backend" not in command
    assert command[command.index("--gpu-id") + 1] == "2"
    assert command[command.index("--bitrate-mbps") + 1] == "12.0"
    assert command[command.index("--output") + 1].endswith("demo_1440p.mp4")


@pytest.mark.parametrize("mask", [None, "2,0", "GPU-A,GPU-B"])
def test_demo_builds_engine_on_selected_gpu(tmp_path, monkeypatch, mask) -> None:
    if mask is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    commands = []
    monkeypatch.setattr(demo_workflow, "_run", commands.append)
    device = BuildDevice("GPU-B", "RTX", "8.9", 13050, "test")

    def inspect(gpu_id):
        assert gpu_id == 1
        return device

    monkeypatch.setattr(demo_workflow, "inspect_build_device", inspect)
    monkeypatch.setattr(demo_workflow, "_valid_engine_cache", lambda paths, dev: dev == device)

    demo_workflow._build_engine(DemoPaths.under(tmp_path), gpu_id=1, force=True)

    assert commands[0][:5] == [
        sys.executable,
        "-m",
        "trtvideo.cli.build_engine",
        "--gpu-id",
        "1",
    ]
    assert "--fresh-timing-cache" in commands[0]


@pytest.mark.parametrize(
    "change", [None, "gpu_uuid", "cuda_version", "tensorrt_version", "legacy", "graph"]
)
def test_engine_cache_bound_to_device_not_ordinal(tmp_path, change):
    paths = DemoPaths.under(tmp_path)
    device = BuildDevice("GPU-A", "RTX", "8.9", 13050, "test")
    for path in (paths.engine, paths.fp16_onnx):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
    record = dict(
        device.metadata(),
        engine_sha256=sha256_file(paths.engine),
        model_sha256=sha256_file(paths.fp16_onnx),
        input={"shape": [1, 3, 720, 1280]},
        output={"shape": [1, 3, 1440, 2560]},
    )
    if change == "legacy":
        record.pop("gpu_uuid")
    elif change == "graph":
        paths.fp16_onnx.write_bytes(b"new model after reconversion")
    elif change:
        record[change] = "other"
    # A new receipt alone does not affect what TensorRT compiled.
    Path(f"{paths.fp16_onnx}.prepare.json").write_text('{"converter":{"policy_version":3}}')
    paths.engine_manifest.write_text(json.dumps(record))
    assert demo_workflow._valid_engine_cache(paths, device) is (change is None)


def test_demo_does_not_rebuild_after_media_error(tmp_path, monkeypatch):
    def failed(command):
        assert "trtvideo.cli.process" in command
        raise DemoError("output not writable")

    monkeypatch.setattr(demo_workflow, "_run", failed)
    monkeypatch.setattr(
        demo_workflow, "_build_engine", lambda *a, **kw: pytest.fail("unexpected rebuild")
    )
    with pytest.raises(DemoError, match="output not writable"):
        demo_workflow._run_process(DemoPaths.under(tmp_path), gpu_id=0)


def test_demo_probe_accepts_video_with_source_audio() -> None:
    probe, packets = _valid_probe()

    observed = validate_demo_probe(
        probe,
        packets,
        DemoVideoContract(width=2560, height=1440),
    )

    assert observed["stream_counts"] == {
        "video": 1,
        "audio": 1,
    }
    assert observed["timestamps"] == "strictly_monotonic"


@pytest.mark.parametrize("tick", [0, True, 1.25])
def test_demo_probe_rejects_invalid_timestamps(tick: object) -> None:
    probe, packets = _valid_probe()
    packets[1]["dts"] = tick

    with pytest.raises(DemoError, match="DTS"):
        validate_demo_probe(
            probe,
            packets,
            DemoVideoContract(width=2560, height=1440),
        )


def test_demo_chroma_summarizes_pinned_frame() -> None:
    observed = summarize_demo_chroma({"ULOW": 106.0, "UHIGH": 150.0, "VLOW": 108.0, "VHIGH": 145.0})

    assert observed == {
        "frame_index": 18,
        "u_percentile_span": 44.0,
        "v_percentile_span": 37.0,
    }


def test_demo_color_preservation_accepts_retained_chroma() -> None:
    observed = validate_demo_color_preservation(
        {"u_percentile_span": 44.0, "v_percentile_span": 37.0},
        {"u_percentile_span": 40.0, "v_percentile_span": 35.0},
    )

    assert observed["u_retention_ratio"] == pytest.approx(40.0 / 44.0)
    assert observed["v_retention_ratio"] == pytest.approx(35.0 / 37.0)


def test_demo_color_preservation_rejects_chroma_collapse() -> None:
    with pytest.raises(DemoError, match="chroma preservation failed"):
        validate_demo_color_preservation(
            {"u_percentile_span": 44.0, "v_percentile_span": 37.0},
            {"u_percentile_span": 20.0, "v_percentile_span": 35.0},
        )


def test_demo_parser_accepts_gpu_and_force() -> None:
    args = build_parser().parse_args(["--root", "/tmp/demo", "--gpu-id", "3", "--force"])

    assert args.root == Path("/tmp/demo")
    assert args.gpu_id == 3
    assert args.force is True
