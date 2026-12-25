"""Short reads, cancellation and diagnostics for the compressed header scan."""

import io
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from trtvideo.video import sequence
from trtvideo.video.color import ColorContractError

START = b"\x00\x00\x01"


@pytest.fixture
def scan(monkeypatch):
    child = MagicMock()
    child.__enter__.return_value = child
    child.wait.return_value = 0
    popen = MagicMock(return_value=child)
    monkeypatch.setattr(sequence.subprocess, "Popen", popen)
    return child, popen


def test_changed_sps_stops_reader_without_waiting_for_more_headers(scan):
    child, popen = scan
    child.stdout.read.side_effect = [
        START + b"\x67first" + START[:2],
        START[2:] + b"\x67changed" + START,
        AssertionError("read past the changed SPS"),
    ]
    with pytest.raises(ColorContractError, match="Changing H264 sequence"):
        sequence.check_sequence(Path("input"), "h264")
    assert popen.call_args.kwargs["bufsize"] == 0
    child.kill.assert_called_once_with()
    child.__exit__.assert_called_once()


def test_metadata_failure_stops_reader_and_preserves_cause(scan):
    child, _ = scan
    child.stdout = io.BytesIO(START + b"\x42sps" + START + b"\x4esei" + START)

    def reject(kind, nal):
        assert kind == 39
        raise ColorContractError("unexpected HDR metadata")

    with pytest.raises(ColorContractError, match="unexpected HDR metadata"):
        sequence.check_sequence(Path("input"), "hevc", hdr_metadata=reject)
    child.kill.assert_called_once_with()
    child.__exit__.assert_called_once()


def test_termination_after_pipe_eof_stops_reader(scan):
    child, _ = scan
    child.stdout = io.BytesIO(START + b"\x67sps")
    child.wait.side_effect = SystemExit(143)
    with pytest.raises(SystemExit) as stopped:
        sequence.check_sequence(Path("input"), "h264")
    assert stopped.value.code == 143
    child.kill.assert_called_once_with()
    child.__exit__.assert_called_once()


@pytest.mark.parametrize("data, status", [(b"", 0), (START + b"\x67sps", 1)])
def test_normal_eof_still_checks_sps_and_ffmpeg_exit_status(scan, data, status):
    child, _ = scan
    child.stdout = io.BytesIO(data)
    child.wait.return_value = status
    with pytest.raises(ColorContractError, match="Cannot inspect H264 headers"):
        sequence.check_sequence(Path("input"), "h264")
    child.kill.assert_not_called()
    child.wait.assert_called_once_with()
