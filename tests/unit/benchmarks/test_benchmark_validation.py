from __future__ import annotations

import copy
from subprocess import CompletedProcess

import pytest

from benchmarks.scripts.contracts.benchmark import INCOMPLETE_MP4, video_timing_errors
from benchmarks.scripts.runtime.validation import (
    OutputContract,
    _final_frame_count,
    probe_output,
    validate_output,
    validate_output_probe,
)


def test_luma_probe_limits_decoder_and_framehash_threads_separately(tmp_path, monkeypatch):
    commands = []

    def run(argv, **kwargs):
        commands.append(argv)
        return CompletedProcess(argv, 0, stdout="{}", stderr="")

    monkeypatch.setattr("subprocess.run", run)
    probe_output(tmp_path / "output.mp4")
    ffmpeg = commands[0]
    split = ffmpeg.index("-i")
    for args in (ffmpeg[:split], ffmpeg[split + 2 :]):
        assert args[args.index("-threads:v") + 1] == "1"


@pytest.mark.parametrize(
    "detail", ["no-moov", "wrong-header", "Permission denied", "Input/output error"]
)
def test_unfinalized_mp4_is_not_a_generic_ffprobe_failure(tmp_path, monkeypatch, detail):
    path = tmp_path / "output.mp4"
    path.write_bytes(b"not media" if detail == "wrong-header" else b"\0\0\0\x18ftypisom")
    stderr = (
        f"[mov,mp4 @ 0xab] moov atom not found\n{path}: Invalid data found when processing input"
        if detail in {"no-moov", "wrong-header"}
        else f"{path}: {detail}"
    )
    monkeypatch.setattr(
        "subprocess.run", lambda argv, **_: CompletedProcess(argv, 1, stdout="", stderr=stderr)
    )
    result = validate_output(path, contract())
    assert not result["valid"]
    assert (result["errors"] == [INCOMPLETE_MP4]) == (detail == "no-moov")
    assert stderr in result.get("details", result["errors"])[0]


@pytest.mark.parametrize("wrong_color", [False, True])
def test_finalized_prefix_must_otherwise_meet_the_contract(tmp_path, monkeypatch, wrong_color):
    probe, packets = canonical_probe(24)
    if wrong_color:
        probe["streams"][0]["color_space"] = "bt470bg"
    monkeypatch.setattr(
        "benchmarks.scripts.runtime.validation.probe_output", lambda _: (probe, packets, None)
    )
    result = validate_output(tmp_path / "output.mp4", contract())
    assert not result["valid"]
    assert (result["errors"] == [INCOMPLETE_MP4]) == (not wrong_color)


def canonical_probe(frames: int = 48) -> tuple[dict, list[dict]]:
    probe = {
        "decoded_video_frames": frames,
        "luma_murmur3": ["0" * 32] * frames,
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
                "nb_frames": str(frames),
                "duration": str(frames / 24),
                "bit_rate": "35000000",
            }
        ],
        "format": {"duration": str(frames / 24), "bit_rate": "35100000"},
    }
    packets = [
        {
            "pts": str(index * 1000),
            "dts": str(index * 1000),
            "flags": "K__" if index % 24 == 0 else "___",
        }
        for index in range(frames)
    ]
    return probe, packets


def contract(frames: int = 48) -> OutputContract:
    return OutputContract(
        width=2560,
        height=1440,
        fps="24/1",
        frames=frames,
        gop_frames=24,
        target_bitrate_mbps=35,
    )


def test_validate_output_probe_accepts_canonical_output() -> None:
    probe, packets = canonical_probe()

    result = validate_output_probe(probe, packets, contract=contract())

    assert result["valid"] is True
    assert result["checks"]["pts_monotonic"] is True
    assert result["checks"]["keyframe_interval"] is True
    assert result["observed"]["keyframe_gaps_frames"] == [24]


@pytest.mark.parametrize(
    "average,grid,observed",
    [
        ("0/0", "24/1", "24/1"),
        ("24/1", "30/1", "24/1"),
        ("24000/1001", "24/1", "24000/1001"),
        ("0/0", "N/A", None),
    ],
)
def test_output_checks_and_reports_the_same_frame_rate(average, grid, observed):
    probe, packets = canonical_probe()
    probe["streams"][0].update(avg_frame_rate=average, r_frame_rate=grid)
    result = validate_output_probe(probe, packets, contract=contract())
    assert result["observed"]["fps"] == observed
    assert result["checks"]["fps"] is (observed == "24/1")
    assert result["valid"] is result["checks"]["fps"]


@pytest.mark.parametrize(
    ("progress", "expected"),
    [
        ("frame=1\nprogress=continue\nframe=48\nprogress=end\n", 48),
        ("frame=0\nprogress=end\n", 0),
        ("frame=3\nprogress=continue\nprogress=end\n", None),
        ("frame=48\n", None),
        ("frame=N/A\nprogress=end\n", None),
    ],
)
def test_decode_requires_completed_frame_count(progress, expected) -> None:
    assert _final_frame_count(progress) == expected


def test_frame_count_does_not_fall_back_to_container_header() -> None:
    probe, packets = canonical_probe()
    probe["decoded_video_frames"] = None
    result = validate_output_probe(probe, packets, contract=contract())
    assert result["checks"]["frame_count"] is False


def test_validate_output_probe_rejects_non_monotonic_timestamps() -> None:
    probe, packets = canonical_probe()
    packets[20]["dts"] = packets[19]["dts"]

    result = validate_output_probe(probe, packets, contract=contract())

    assert result["valid"] is False
    assert result["checks"]["dts_monotonic"] is False
    assert any("index 20" in error for error in result["errors"])


@pytest.mark.parametrize("tick", [True, 1.25, "1.25", None])
def test_invalid_timestamp_reports_exact_packet_index(tick: object) -> None:
    probe, packets = canonical_probe()
    packets[1]["pts"] = tick
    result = validate_output_probe(probe, packets, contract=contract())
    assert result["checks"]["dts_monotonic"]
    assert result["errors"] == ["pts_monotonic: invalid packet at index 1"]


@pytest.mark.parametrize("tail", [0, 1, 16, 25, 26, 57])
def test_final_gop_may_be_short_but_must_end_within_one_interval(tail):
    # 42 keyframes, all interior intervals within 24 +/- 1, last key at 1000 - tail.
    delta = 16 - tail
    gaps = [25 if delta > 0 else 23] * abs(delta) + [24] * (41 - abs(delta))
    observed = {
        "fps": "24/1",
        "duration_sec": 1000 / 24,
        "keyframe_count": 42,
        "keyframe_gaps_frames": gaps,
    }
    errors = video_timing_errors(observed, frames=1000, fps="24/1", gop_frames=24)
    assert ("keyframe_interval" not in errors) == (tail in {1, 16, 25})
    assert not video_timing_errors(observed, frames=1000, fps="24/1", gop_frames=None)


def test_validate_output_probe_checks_last_gop_after_valid_keyframe_gaps():
    probe, packets = canonical_probe(1000)
    for index, packet in enumerate(packets):
        packet["flags"] = "K__" if index <= 943 and index % 23 == 0 else "___"
    result = validate_output_probe(probe, packets, contract=contract(1000))
    assert result["checks"]["keyframe_interval"] is False
    probe, packets = canonical_probe(5)
    assert validate_output_probe(probe, packets, contract=contract(5))["valid"]


def test_validate_output_probe_rejects_missing_keyframes() -> None:
    probe, packets = canonical_probe()
    for packet in packets[1:]:
        packet["flags"] = "___"

    result = validate_output_probe(probe, packets, contract=contract())

    assert result["valid"] is False
    assert result["checks"]["keyframe_interval"] is False


def test_validate_output_probe_rejects_bitrate_outside_tolerance() -> None:
    probe, packets = canonical_probe()
    probe["streams"][0]["bit_rate"] = "28000000"

    result = validate_output_probe(probe, packets, contract=contract())

    assert result["valid"] is False
    assert result["checks"]["bitrate"] is False
    assert result["observed"]["bitrate_relative_delta"] == 0.2


def test_validate_output_probe_rejects_decode_error_and_color_shift() -> None:
    probe, packets = canonical_probe()
    invalid_probe = copy.deepcopy(probe)
    invalid_probe["streams"][0]["color_space"] = "bt470bg"

    result = validate_output_probe(
        invalid_probe,
        packets,
        contract=contract(),
        decode_error="invalid DTS",
    )

    assert result["valid"] is False
    assert result["checks"]["full_decode"] is False
    assert result["checks"]["color_space"] is False
