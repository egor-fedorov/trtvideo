import json
import subprocess
import sys

import pytest

from trtvideo.cli.process import build_parser, process_config_from_args


def test_parser_uses_single_gpu_resident_contract() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--engine",
            "models/engines/model.engine",
            "--input",
            "videos/input.mp4",
        ]
    )

    assert parser.prog == "trtvideo"
    assert process_config_from_args(args).codec == "h264"
    assert args.bitrate_mbps is None
    assert args.result_json is None
    assert args.progress_jsonl is None


def test_hdr_preserve_defaults_to_hevc() -> None:
    args = build_parser().parse_args(
        ["--engine", "model.engine", "--input", "in.mp4", "--hdr-mode", "preserve"]
    )
    assert process_config_from_args(args).codec == "hevc"


def test_cli_arguments_map_to_typed_process_config() -> None:
    args = build_parser().parse_args(
        [
            "--engine",
            "models/model.engine",
            "--input",
            "videos/input.mp4",
            "--max-frames",
            "12",
            "--profile-json",
            "artefacts/profile.json",
            "--result-json",
            "artefacts/result.json",
            "--progress-jsonl",
            "artefacts/progress.jsonl",
        ]
    )

    config = process_config_from_args(args)

    assert str(config.engine_path) == "models/model.engine"
    assert str(config.output_path) == "videos/input_processed.mp4"
    assert config.max_frames == 12
    assert str(config.profile_json_path) == "artefacts/profile.json"
    assert str(config.result_json_path) == "artefacts/result.json"
    assert str(config.progress_jsonl_path) == "artefacts/progress.jsonl"


@pytest.mark.parametrize("removed_option", ["--backend", "--crf", "--cuda-graph"])
def test_removed_backend_options_are_rejected(removed_option: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "--engine",
                "models/engines/model.engine",
                "--input",
                "videos/input.mp4",
                removed_option,
                "nvcodec" if removed_option == "--backend" else "18",
            ]
        )


def test_engine_is_required() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--input", "videos/input.mp4"])


def test_profile_help_warns_about_serialized_non_throughput_measurement() -> None:
    help_text = " ".join(build_parser().format_help().split())

    assert "serializes the pipeline per frame" in help_text
    assert "FPS is not throughput" in help_text


def test_machine_output_help_distinguishes_result_json_from_progress_jsonl() -> None:
    help_text = " ".join(build_parser().format_help().split())

    assert "--result-json" in help_text
    assert "versioned completion document" in help_text
    assert "--progress-jsonl" in help_text
    assert "interval progress events as JSON Lines" in help_text


@pytest.mark.parametrize("flag", ["--result-json", "--progress-jsonl", "--quiet"])
def test_native_warnings_do_not_pollute_machine_stdout(tmp_path, flag):
    script = """
import ctypes
import os
from unittest.mock import Mock, patch
from trtvideo.cli.process import main
from trtvideo.pipelines import nvcodec
from trtvideo.video.metadata import VideoMetadata

def execute(self, times, engine_digest):
    assert engine_digest is None
    os.write(1, b"native warning\\n")
    ctypes.CDLL(None).puts(b"buffered warning")
    print("python warning")
    self._runtime_engine = Mock(output_w=640, output_h=384, gpu_name="GPU")
    self._working_output().write_bytes(b"output")
    times.append(0.1)
    self._progress_writer.write(nvcodec.build_progress_event(
        processed_frames=1, total_frames=1, frame_loop_elapsed_sec=0.1,
        last_frame_processing_sec=0.1, window_frames=1, window_elapsed_sec=0.1,
    ))
    return 0.1, 0.2

info = VideoMetadata(320, 192, 24, "24/1", 1, pix_fmt="yuv420p")
with (
    patch.object(nvcodec, "probe_video", return_value=info),
    patch.object(nvcodec, "validate_video_clock"),
    patch("trtvideo.video.output.transaction.preflight_output_container"),
    patch.object(nvcodec.NvcodecPipeline, "_execute_pipeline", execute),
):
    main()
"""
    engine, source = tmp_path / "engine", tmp_path / "in.mkv"
    engine.touch()
    source.touch()
    args = [flag, "-"] if flag != "--quiet" else ["--quiet"]
    result = subprocess.run(
        [sys.executable, "-c", script, "--engine", engine, "--input", source, *args],
        capture_output=True,
        text=True,
        check=True,
    )
    for warning in ("native warning", "buffered warning", "python warning"):
        assert warning in result.stderr
    if flag == "--quiet":
        assert not result.stdout
    elif flag == "--result-json":
        assert json.loads(result.stdout)["status"] == "completed"
    else:
        assert [json.loads(line)["event"] for line in result.stdout.splitlines()] == ["progress"]
