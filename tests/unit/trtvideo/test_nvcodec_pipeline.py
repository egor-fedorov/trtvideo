import subprocess
import sys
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
from trtvideo.video.metadata import VideoMetadata

INFO = VideoMetadata(320, 192, 24, "24/1", 10, pix_fmt="yuv420p", time_base=Fraction(1, 24))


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


@pytest.mark.parametrize(
    "mode, surface, profile",
    [(None, "NV12", None), ("preserve", "P010", "main10"), ("tonemap", "NV12", None)],
)
def test_encoder_dispatch(tmp_path, monkeypatch, mode, surface, profile):
    config = ProcessConfig(
        tmp_path / "engine",
        tmp_path / "in.mp4",
        tmp_path / "out.mp4",
        hdr_mode=mode,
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
        patch.object(nvcodec, "NvcodecFrameProcessor") as sdr_processor,
        patch.object(nvcodec, "HdrFrameProcessor") as hdr_processor,
        patch.object(nvcodec, "TimedVideoTrack"),
    ):
        pipeline._setup_encoder()

    if hdr:
        hdr_processor.assert_called_once_with(runtime, hdr, config.gpu_id, source_peak=1000)
        sdr_processor.assert_not_called()
        assert pipeline._frame_processor is hdr_processor.return_value
    else:
        sdr_processor.assert_called_once_with(
            runtime, color_spec_name=BT709.cvcuda_spec_name, limited_range=True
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

    def fail_during_processing(frame_times):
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
