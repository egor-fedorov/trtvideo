import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from trtvideo.pipelines import nvcodec
from trtvideo.pipelines.config import PipelineError, ProcessConfig
from trtvideo.runtime.errors import EngineError
from trtvideo.video.color import ColorTags
from trtvideo.video.hdr import BT709, PQ, HdrContract
from trtvideo.video.hevc_hdr import StaticHdr
from trtvideo.video.metadata import VideoMetadata

INFO = VideoMetadata(320, 192, 24, "24/1", 10, pix_fmt="yuv420p", time_base=Fraction(1, 24))


@pytest.mark.parametrize("order", ["tt", "tb", "bb", "bt", "progressive", "unknown", None])
def test_sdr_rejects_only_explicit_interlacing(tmp_path, order):
    pipeline = nvcodec.NvcodecPipeline(
        ProcessConfig(tmp_path / "engine", tmp_path / "in.mp4", tmp_path / "out.mp4")
    )
    info = replace(INFO, field_order=order, start_pts=0)
    if order in ("progressive", "unknown", None):
        pipeline._validate_video_input(info)
    else:
        with pytest.raises(PipelineError, match="Deinterlace to progressive"):
            pipeline._validate_video_input(info)


def test_missing_ffmpeg_during_header_scan_is_a_pipeline_error(tmp_path, monkeypatch):
    config = ProcessConfig(tmp_path / "engine", tmp_path / "input.mp4", tmp_path / "out.mp4")
    config.input_path.touch()
    config.engine_path.touch()
    info = replace(INFO, codec_name="h264", start_pts=0)
    monkeypatch.setattr(nvcodec, "probe_video", lambda path: info)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(PipelineError, match="ffmpeg"):
        nvcodec.NvcodecPipeline(config).run()
    assert not config.output_path.exists()


def test_progress_not_replaced_on_missing_engine_or_late_input_alias(tmp_path):
    log = tmp_path / "progress.jsonl"
    log.write_bytes(b"previous")
    config = ProcessConfig(
        tmp_path / "engine", tmp_path / "in.mp4", tmp_path / "out.mp4", progress_jsonl_path=log
    )
    with pytest.raises(PipelineError, match="Engine not found"):
        nvcodec.NvcodecPipeline(config).run()
    assert log.read_bytes() == b"previous"

    config.engine_path.touch()
    config.input_path.hardlink_to(log)
    with pytest.raises(PipelineError, match="overlapping"):
        nvcodec.NvcodecPipeline(config).run()
    assert config.input_path.read_bytes() == b"previous"


def test_pipeline_import_without_site_packages():
    # A fresh interpreter cannot borrow native modules from another test or the dev image.
    subprocess.run(
        [
            sys.executable,
            "-E",
            "-S",
            "-c",
            "from trtvideo.pipelines.nvcodec import NvcodecPipeline",
        ],
        cwd=Path(nvcodec.__file__).resolve().parents[2],
        check=True,
    )


@pytest.mark.parametrize("unsupported", [False, True])
def test_native_encoder_error_preserves_cause_and_existing_output(
    tmp_path, monkeypatch, unsupported
):
    class CodecError(Exception):
        pass

    class Unsupported(Exception):
        pass

    config = ProcessConfig(
        tmp_path / "engine", tmp_path / "in.mp4", tmp_path / "out.mp4", bitrate_mbps=1, quiet=True
    )
    config.engine_path.touch()
    config.input_path.touch()
    config.output_path.write_bytes(b"previous")
    pipeline = nvcodec.NvcodecPipeline(config)
    runtime = SimpleNamespace(input_w=320, input_h=192, output_w=320, output_h=192)
    decoder = Mock()
    failure = (Unsupported if unsupported else CodecError)(
        "CreateEncoder : \nError code : 8\nat /project/src/encoder.cpp:42"
    )
    monkeypatch.setitem(
        sys.modules,
        "PyNvVideoCodec",
        SimpleNamespace(
            PyNvVCException=CodecError,
            PyNvVCExceptionUnsupported=Unsupported,
            ThreadedDecoder=Mock(return_value=decoder),
            OutputColorType=Mock(),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "trtvideo.runtime.cvcuda_tensorrt",
        SimpleNamespace(CvcudaTensorRTRuntime=Mock(return_value=runtime)),
    )
    monkeypatch.setattr(nvcodec, "probe_video", lambda path: replace(INFO, start_pts=0))
    monkeypatch.setattr("trtvideo.video.output.transaction.preflight_output_container", Mock())
    monkeypatch.setattr(pipeline, "_setup_encoder", Mock(side_effect=failure))
    with pytest.raises(
        PipelineError,
        match=r"NVENC initialization \(320x192\) failed: CreateEncoder : Error code : 8$",
    ) as raised:
        pipeline.run()
    assert raised.value.__cause__ is failure
    decoder.end.assert_called_once_with()
    assert config.output_path.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {config.engine_path, config.input_path, config.output_path}


@pytest.mark.parametrize("source", ["video_bit_rate", "container_bit_rate"])
def test_auto_bitrate_rejects_vbv_overflow_before_opening_codecs(tmp_path, monkeypatch, source):
    config = ProcessConfig(tmp_path / "engine", tmp_path / "in.mp4", tmp_path / "out.mp4")
    pipeline = nvcodec.NvcodecPipeline(config)
    pipeline._info = replace(INFO, **{source: 1_000_000_000})
    runtime = SimpleNamespace(input_w=320, input_h=192, output_w=640, output_h=384)
    monkeypatch.setitem(
        sys.modules,
        "trtvideo.runtime.cvcuda_tensorrt",
        SimpleNamespace(CvcudaTensorRTRuntime=Mock(return_value=runtime)),
    )
    with (
        patch.object(pipeline, "_setup_decoder") as decoder,
        patch.object(pipeline, "_setup_encoder") as encoder,
        pytest.raises(PipelineError, match=r"2297396709.*--bitrate-mbps"),
    ):
        pipeline._execute_pipeline(Mock(), None)
    decoder.assert_not_called()
    encoder.assert_not_called()


@pytest.mark.parametrize("manual, expected", [(None, 2**31 - 1), (35.0, 35_000_000)])
def test_auto_bitrate_accepts_limit_and_respects_override(tmp_path, manual, expected):
    pipeline = nvcodec.NvcodecPipeline(
        ProcessConfig(
            tmp_path / "engine", tmp_path / "in.mp4", tmp_path / "out.mp4", bitrate_mbps=manual
        )
    )
    pipeline._info = replace(INFO, video_bit_rate=2**31 - 1)
    scale = 2 if manual else 1
    runtime = SimpleNamespace(input_w=320, input_h=192, output_w=320 * scale, output_h=192 * scale)
    assert pipeline._resolve_bitrate(runtime) == expected


@pytest.mark.parametrize(
    "mode, surface, profile",
    [(None, "NV12", None), ("preserve", "P010", "main10"), ("tonemap", "NV12", None)],
)
@pytest.mark.parametrize("cuda_wait", ["auto", "blocking"])
def test_encoder_dispatch(tmp_path, monkeypatch, mode, surface, profile, cuda_wait):
    config = ProcessConfig(
        tmp_path / "engine",
        tmp_path / "in.mp4",
        tmp_path / "out.mp4",
        hdr_mode=mode,
        cuda_wait=cuda_wait,
        codec="hevc" if mode == "preserve" else "h264",
        bitrate_mbps=1,
        quiet=True,
    )
    pipeline = nvcodec.NvcodecPipeline(config)
    hdr = HdrContract(mode, ColorTags("tv", "bt2020nc", PQ, "bt2020"), "left") if mode else None
    pipeline._hdr = hdr
    pipeline._color = hdr.output if hdr else BT709
    pipeline._info = INFO
    pipeline._track_path = tmp_path / "track.mp4"
    runtime = pipeline._runtime_engine = Mock(output_w=640, output_h=384, stream_handle=7)
    create_encoder = Mock()
    monkeypatch.setitem(
        sys.modules, "PyNvVideoCodec", SimpleNamespace(CreateEncoder=create_encoder)
    )
    with (
        patch.object(nvcodec, "create_sdr_processor") as sdr_processor,
        patch.object(nvcodec, "HdrFrameProcessor") as hdr_processor,
        patch.object(nvcodec, "TimedVideoTrack"),
    ):
        pipeline._setup_encoder(pipeline._resolve_bitrate(runtime))

    if hdr:
        hdr_processor.assert_called_once_with(runtime, hdr, config.gpu_id, source_peak=1000)
        sdr_processor.assert_not_called()
        assert pipeline._frame_processor is hdr_processor.return_value
    else:
        sdr_processor.assert_called_once_with(
            runtime,
            gpu=config.gpu_id,
            color_spec_name=BT709.cvcuda_spec_name,
            limited_range=True,
            wait_before_input=cuda_wait == "blocking",
        )
        hdr_processor.assert_not_called()
        assert pipeline._frame_processor is sdr_processor.return_value
    assert create_encoder.call_args.args == (640, 384, surface, False)
    assert create_encoder.call_args.kwargs.get("profile") == profile


def test_run_preserves_processing_error_and_existing_output_if_cleanup_fails(tmp_path, monkeypatch):
    config = ProcessConfig(
        tmp_path / "engine", tmp_path / "in.mp4", tmp_path / "out.mp4", quiet=True
    )
    config.engine_path.touch()
    config.input_path.touch()
    config.output_path.write_bytes(b"previous")
    pipeline = nvcodec.NvcodecPipeline(config)
    track = Mock()
    track.close.side_effect = OSError("track trailer failed")
    failure = EngineError("inference failed")

    def fail_during_processing(frame_times, engine_digest):
        assert engine_digest is None
        pipeline._track = track
        pipeline._working_output().write_bytes(b"unfinished")
        raise failure

    monkeypatch.setattr(nvcodec, "probe_video", lambda path: INFO)
    monkeypatch.setattr(nvcodec, "validate_video_clock", lambda path, info: None)
    monkeypatch.setattr("trtvideo.video.output.transaction.preflight_output_container", Mock())
    monkeypatch.setattr(pipeline, "_execute_pipeline", fail_during_processing)
    with pytest.raises(PipelineError, match="inference failed") as raised:
        pipeline.run()

    assert raised.value.__cause__ is failure
    assert any("track trailer failed" in note for note in failure.__notes__)
    track.close.assert_called_once_with()
    assert config.output_path.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {config.engine_path, config.input_path, config.output_path}


@pytest.mark.parametrize(
    "field, value",
    [
        ("pix_fmt", "yuvj420p"),
        ("codec_name", "hevc"),
        ("color_range", "pc"),
        ("color_space", "bt709"),
        ("color_transfer", None),
        ("color_primaries", "bt470bg"),
    ],
)
def test_sdr_mux_mismatch_prevents_publication(tmp_path, monkeypatch, field, value):
    config = ProcessConfig(
        tmp_path / "engine", tmp_path / "in.mp4", tmp_path / "out.mp4", quiet=True
    )
    config.engine_path.touch()
    config.input_path.touch()
    config.output_path.write_bytes(b"previous")
    pipeline = nvcodec.NvcodecPipeline(config)
    tagged = replace(
        INFO,
        codec_name="h264",
        start_pts=0,
        chroma_location="center",
        color_range="tv",
        color_space="smpte170m",
        color_primaries="smpte170m",
        color_transfer="smpte170m",
    )

    def finalize(frame_times, engine_digest):
        pipeline._runtime_engine = Mock(output_w=320, output_h=192)
        pipeline._timeline = Mock(first=0, end=10)
        pipeline._encoder = Mock()
        pipeline._track = Mock()
        pipeline._working_output().write_bytes(b"wrong tags")
        pipeline._finalize()

    monkeypatch.setattr(nvcodec, "probe_video", lambda path: tagged)
    monkeypatch.setattr(nvcodec, "check_sequence", Mock())
    monkeypatch.setattr("trtvideo.video.output.transaction.preflight_output_container", Mock())
    monkeypatch.setattr(
        nvcodec, "remux_track", Mock(return_value=replace(tagged, **{field: value}))
    )
    monkeypatch.setattr(pipeline, "_execute_pipeline", finalize)
    with pytest.raises(PipelineError, match=f"Final mux reported {field}="):
        pipeline.run()
    assert config.output_path.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {config.engine_path, config.input_path, config.output_path}


@pytest.mark.parametrize("fmt", ["yuv420p", "yuvj420p"])
def test_sdr_mux_accepts_full_range_and_equivalent_primaries(fmt):
    output = replace(
        INFO,
        codec_name="hevc",
        pix_fmt=fmt,
        color_range="pc",
        color_space="bt709",
        color_transfer="bt709",
        color_primaries="ebu3213",
    )
    ColorTags("pc", "bt709", "bt709", "jedec-p22").verify_sdr_output(output, "hevc")


@pytest.mark.parametrize("with_light", [False, True])
def test_finalize_releases_drained_codecs_before_postprocessing(tmp_path, monkeypatch, with_light):
    pipeline = nvcodec.NvcodecPipeline(
        ProcessConfig(
            tmp_path / "engine",
            tmp_path / "in.mp4",
            tmp_path / "out.mp4",
            hdr_mode="preserve",
            codec="hevc",
            quiet=True,
        )
    )
    pipeline._info = INFO
    pipeline._hdr = HdrContract("preserve", ColorTags("tv", "bt2020nc", PQ, "bt2020"), "left")
    pipeline._color = pipeline._hdr.output
    pipeline._track_path = tmp_path / "track.mp4"
    pipeline._working_output_path = tmp_path / "staged.mp4"
    pipeline._runtime_engine = Mock(output_w=320, output_h=192)
    calls = Mock()
    pipeline._decoder, pipeline._encoder = calls.decoder, calls.encoder
    pipeline._track, pipeline._timeline = calls.track, calls.timeline
    calls.timeline.first, calls.timeline.end = 0, 100
    proc = pipeline._frame_processor = Mock(spec=nvcodec.HdrFrameProcessor)

    def postprocess(*args, **kwargs):
        assert pipeline._decoder is None and pipeline._encoder is None and pipeline._track is None
        assert [c[0] for c in calls.mock_calls] == [
            "encoder.EndEncode",
            "timeline.receive",
            "timeline.check_complete",
            "decoder.end",
            "track.close",
        ]
        raise RuntimeError("reached postprocessing")

    if with_light:
        pipeline._static_hdr = StaticHdr(light=(1000, 200))
        proc.measure_light.side_effect = postprocess
    monkeypatch.setattr(nvcodec, "remux_track", postprocess)
    with pytest.raises(RuntimeError, match="reached postprocessing"):
        pipeline._finalize()
    assert proc.measure_light.call_count == int(with_light)
    pipeline._cleanup()
    calls.decoder.end.assert_called_once()


def test_cleanup_attempts_every_release_once_and_preserves_first_error(tmp_path):
    pipeline = nvcodec.NvcodecPipeline(
        ProcessConfig(tmp_path / "engine", tmp_path / "in", tmp_path / "out")
    )
    track = pipeline._track = Mock()
    track.close.side_effect = OSError("track failed")
    decoder = pipeline._decoder = Mock()
    decoder.end.side_effect = RuntimeError("decoder failed")
    proc = pipeline._frame_processor = Mock(spec=nvcodec.HdrFrameProcessor)
    proc.close.side_effect = RuntimeError("processor failed")
    with pytest.raises(OSError, match="track failed") as raised:
        pipeline._cleanup()
    assert raised.value.__notes__ == [
        "Cleanup also failed: decoder failed",
        "Cleanup also failed: processor failed",
    ]
    pipeline._cleanup()
    track.close.assert_called_once()
    decoder.end.assert_called_once()
    proc.close.assert_called_once()
