import json
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import pytest

from trtvideo.cli.main import main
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
    assert process_config_from_args(args).cuda_wait == "auto"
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
            "--cuda-wait",
            "blocking",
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
    assert config.cuda_wait == "blocking"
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


def test_invalid_wait_policy_is_rejected_before_loading_cuda() -> None:
    with pytest.raises(SystemExit):
        main(["--input", "in.mp4", "--engine", "model.engine", "--cuda-wait", "spin"])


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


def test_processing_respects_caller_signal_handling(monkeypatch):
    args = ["--engine", "model.engine", "--input", "input.mp4"]
    monkeypatch.setattr(sys, "argv", ["trtvideo", *args])
    with (
        patch("trtvideo.pipelines.nvcodec.NvcodecPipeline.run"),
        patch("signal.getsignal", return_value=signal.SIG_DFL) as current,
        patch("signal.signal") as install,
        ThreadPoolExecutor(1) as pool,
    ):
        main(args)
        pool.submit(main).result()
        current.return_value = signal.SIG_IGN
        main()
        current.return_value = Mock()
        main()
    install.assert_not_called()


@pytest.mark.parametrize("stage", ["processing", "committed"])
def test_sigterm_cleans_up_without_reporting_success(tmp_path, stage):
    # Deliver a real signal inside the child at a known point in the output transaction.
    script = """
import signal
import sys
from unittest.mock import Mock, patch
from trtvideo.cli.main import main
from trtvideo.pipelines import nvcodec
from trtvideo.video.metadata import VideoMetadata
from trtvideo.video.output import commit_atomic_output

stage = sys.argv.pop(1)
track = Mock()

def execute(self, times, engine_digest):
    self._track = track
    self._track_path.write_bytes(b"track")
    self._working_output().write_bytes(b"new")
    if stage == "processing":
        signal.raise_signal(signal.SIGTERM)
    return 0.1, 0.2

def commit(staged, output):
    commit_atomic_output(staged, output)
    signal.raise_signal(signal.SIGTERM)

info = VideoMetadata(320, 192, 24, "24/1", 1, pix_fmt="yuv420p")
previous = signal.getsignal(signal.SIGTERM)
with (
    patch.object(nvcodec, "probe_video", return_value=info),
    patch.object(nvcodec, "validate_video_clock"),
    patch("trtvideo.video.output.transaction.preflight_output_container"),
    patch("trtvideo.video.output.transaction.commit_atomic_output", commit),
    patch.object(nvcodec.NvcodecPipeline, "_execute_pipeline", execute),
):
    try:
        main()
    finally:
        assert signal.getsignal(signal.SIGTERM) is previous
        track.close.assert_called_once_with()
"""
    engine, source, output = tmp_path / "engine", tmp_path / "in.mkv", tmp_path / "out.mkv"
    engine.touch()
    source.touch()
    output.write_bytes(b"previous")
    args = ["--engine", engine, "--input", source, "--output", output]
    result = subprocess.run(
        [sys.executable, "-c", script, stage, *args, "--quiet", "--result-json", "-"],
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 128 + signal.SIGTERM, result.stderr
    assert not result.stdout and b"Traceback" not in result.stderr
    assert output.read_bytes() == (b"previous" if stage == "processing" else b"new")
    assert set(tmp_path.iterdir()) == {engine, source, output}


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
    times.record(0.1)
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
        assert json.loads(result.stdout)["request"]["cuda_wait"] == "auto"
    else:
        assert [json.loads(line)["event"] for line in result.stdout.splitlines()] == ["progress"]
