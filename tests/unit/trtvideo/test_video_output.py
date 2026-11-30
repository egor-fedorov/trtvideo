import os
import stat
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import trtvideo.video.output.preservation as output_preservation
import trtvideo.video.output.transaction as output_transaction
from trtvideo.video.metadata import VideoTrackProperties
from trtvideo.video.output import (
    AtomicOutputTransaction,
    MediaPreservationError,
    build_container_preflight_command,
    build_ffmpeg_stream_copy_args,
    commit_atomic_output,
    create_staging_output,
    preflight_output_container,
)
from trtvideo.video.output.timed_track import TimedVideoTrack


@pytest.mark.parametrize("fail", [False, True])
def test_timed_track_finalizes_only_once_even_on_error(tmp_path, monkeypatch, fail):
    mux = Mock()
    nvc = SimpleNamespace(FFmpegMuxer=Mock(return_value=mux), MEDIA_FORMAT=SimpleNamespace(MP4=0))
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", nvc)
    track = TimedVideoTrack(tmp_path / "track.mp4", "h264", 320, 192, Fraction(24), Fraction(1, 24))
    if fail:
        mux.Finalize.side_effect = OSError("trailer failed")
        with pytest.raises(OSError, match="trailer failed"):
            track.close()
    else:
        track.close()
    track.close()
    mux.Finalize.assert_called_once_with()


def test_stream_copy_args_include_every_non_video_stream() -> None:
    assert build_ffmpeg_stream_copy_args() == [
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-map",
        "1:s?",
        "-map",
        "1:d?",
        "-map",
        "1:t?",
        "-map_metadata",
        "1",
        "-map_chapters",
        "1",
        "-c",
        "copy",
    ]


def test_video_tag_contract_ignores_technical_tags_and_muxer_defaults() -> None:
    assert (
        VideoTrackProperties.from_stream(
            {
                "tags": {
                    "language": "und",
                    "HANDLER_NAME": "VideoHandler",
                    "encoder": "old",
                    "rotate": "90",
                    "DURATION": "00:10:00",
                    "BPS": "10",
                    "color_space": "bt709",
                },
                "disposition": {"attached_pic": 1, "default": 0},
            }
        )
        == VideoTrackProperties()
    )


@pytest.mark.parametrize(
    "flag",
    ["default", "original", "dub", "comment", "forced", "hearing_impaired", "visual_impaired"],
)
def test_video_dispositions_must_survive(flag: str) -> None:
    props = VideoTrackProperties.from_stream({"disposition": {flag: 1}})
    assert props.dispositions == {flag}
    with pytest.raises(MediaPreservationError, match=f"{flag}=1"):
        output_preservation.verify_video_track(props, VideoTrackProperties(), Path("out.mp4"))
    with pytest.raises(MediaPreservationError, match=f"{flag}=0"):
        output_preservation.verify_video_track(VideoTrackProperties(), props, Path("out.mkv"))


def test_stream_copy_args_omit_chapters_for_shortened_output() -> None:
    args = build_ffmpeg_stream_copy_args(preserve_chapters=False)

    assert args[args.index("-map_chapters") + 1] == "-1"


def test_preflight_uses_selected_container_and_preservation_contract() -> None:
    command = build_container_preflight_command(
        input_path="input.mkv",
        output_path="probe.mp4",
        preserve_chapters=True,
    )

    assert command[-1] == "probe.mp4"
    assert command[command.index("1:a?") - 1 : command.index("1:a?") + 1] == ["-map", "1:a?"]
    assert command[command.index("1:t?") - 1 : command.index("1:t?") + 1] == ["-map", "1:t?"]
    assert command[command.index("-map_chapters") + 1] == "1"


def test_preflight_recommends_mkv_for_incompatible_mp4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        output_preservation.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1,
            stderr="codec not supported in container",
        ),
    )

    with pytest.raises(MediaPreservationError, match=r"Use an \.mkv output"):
        preflight_output_container(
            "input.mkv",
            "output.mp4",
            preserve_chapters=True,
        )


def test_preflight_rejects_overwriting_input() -> None:
    with pytest.raises(MediaPreservationError, match="must be different"):
        preflight_output_container(
            "input.mkv",
            "./input.mkv",
            preserve_chapters=True,
        )


def test_atomic_output_replaces_target_only_after_commit(tmp_path: Path) -> None:
    output = tmp_path / "output.mkv"
    output.write_text("old", encoding="utf-8")
    output.chmod(0o640)

    temporary = create_staging_output(str(output))
    assert output.read_text(encoding="utf-8") == "old"
    temporary.write_text("complete", encoding="utf-8")

    commit_atomic_output(temporary, str(output))

    assert output.read_text(encoding="utf-8") == "complete"
    assert stat.S_IMODE(output.stat().st_mode) == 0o640
    assert not temporary.exists()


@pytest.mark.parametrize("umask", [0o022, 0o027, 0o077])
def test_new_output_has_normal_file_permissions_but_staging_is_private(
    tmp_path: Path, umask: int
) -> None:
    previous = os.umask(umask)
    try:
        control = tmp_path / "control"
        control.touch()
        output = tmp_path / "video.mp4"
        temporary = create_staging_output(str(output))
        assert stat.S_IMODE(temporary.stat().st_mode) == 0o600
        assert not output.exists()
        commit_atomic_output(temporary, str(output))
        assert stat.S_IMODE(output.stat().st_mode) == stat.S_IMODE(control.stat().st_mode)
    finally:
        os.umask(previous)


def test_output_transaction_commits_only_after_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "input.mkv"
    output = tmp_path / "output.mkv"
    output.write_text("old", encoding="utf-8")
    monkeypatch.setattr(
        output_transaction,
        "preflight_output_container",
        lambda *_a, **_kw: None,
    )

    with AtomicOutputTransaction(str(source), str(output), preserve_chapters=True) as staging:
        assert output.read_text(encoding="utf-8") == "old"
        staging.write_text("complete", encoding="utf-8")

    assert output.read_text(encoding="utf-8") == "complete"
    assert not staging.exists()


def test_output_transaction_rolls_back_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "input.mkv"
    output = tmp_path / "output.mkv"
    output.write_text("old", encoding="utf-8")
    monkeypatch.setattr(
        output_transaction,
        "preflight_output_container",
        lambda *_a, **_kw: None,
    )

    with (
        pytest.raises(RuntimeError, match="processing failed"),
        AtomicOutputTransaction(str(source), str(output), preserve_chapters=True) as staging,
    ):
        staging.write_text("partial", encoding="utf-8")
        raise RuntimeError("processing failed")

    assert output.read_text(encoding="utf-8") == "old"
    assert not staging.exists()
