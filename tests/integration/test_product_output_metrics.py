import subprocess
from pathlib import Path

import pytest

from benchmarks.scripts.quality.product_output import (
    ProductOutputError,
    parse_metric_log,
    run_metrics,
)
from benchmarks.scripts.runtime.environment import sha256_file

pytestmark = pytest.mark.docker


@pytest.fixture
def reference(tmp_path: Path) -> Path:
    path = tmp_path / "reference.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=96x64:r=12:d=1",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.mark.parametrize("identical", [True, False])
def test_metrics_match_independent_decodes(reference, tmp_path, monkeypatch, identical):
    monkeypatch.chdir(tmp_path)
    output = Path("candidate's results: [set], 01; metrics")
    output.mkdir()
    candidate = Path(reference.name)
    if not identical:
        candidate = Path("re-encoded candidate.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(reference),
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-crf",
                "38",
                str(candidate),
            ],
            check=True,
        )
    metrics = run_metrics(
        Path(reference.name),
        candidate,
        output_dir=output,
        expected_frames=12,
        root=tmp_path,
    )
    assert metrics["psnr"]["exact"] is identical
    assert (metrics["ssim"]["all"] == 1) is identical
    for metric in ("psnr", "ssim"):
        evidence = metrics[metric]
        # Independent two-input, single-metric decode used before the combined graph.
        legacy = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostats",
                "-i",
                str(reference),
                "-i",
                str(candidate),
                "-filter_complex",
                "[0:v]settb=AVTB,setpts=PTS-STARTPTS[r];"
                "[1:v]settb=AVTB,setpts=PTS-STARTPTS[c];"
                f"[r][c]{metric}=stats_file=legacy.stats.log",
                "-an",
                "-f",
                "null",
                "-",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        for field, value in parse_metric_log(metric, legacy.stderr).items():
            assert evidence[field] == value
        stats = output / f"{metric}.stats.log"
        assert stats.read_bytes() == Path("legacy.stats.log").read_bytes()
        assert evidence["stats_path"] == stats.as_posix()
        assert evidence["stats_sha256"] == sha256_file(stats)
        assert evidence["frames"] == len(stats.read_text().splitlines()) == 12
        assert not Path(stats.name).exists()
        log = output / "metrics.ffmpeg.log"
        assert evidence["ffmpeg_log"] == log.as_posix()
        assert evidence["ffmpeg_log_sha256"] == sha256_file(log)


@pytest.mark.parametrize("short_reference", [False, True])
def test_metrics_reject_short_inputs(reference, tmp_path, short_reference):
    short = tmp_path / "short.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(reference),
            "-frames:v",
            "7",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            str(short),
        ],
        check=True,
    )
    inputs = (short, reference) if short_reference else (reference, short)
    with pytest.raises(ProductOutputError, match="compared 7 frames, expected 12"):
        run_metrics(*inputs, output_dir=tmp_path, expected_frames=12, root=tmp_path)


def test_metrics_reject_failed_decode(reference, tmp_path):
    invalid = tmp_path / "invalid.mp4"
    invalid.write_bytes(b"not an MP4")
    with pytest.raises(ProductOutputError, match="FFmpeg metrics failed"):
        run_metrics(reference, invalid, output_dir=tmp_path, expected_frames=12, root=tmp_path)
    assert (tmp_path / "metrics.ffmpeg.log").stat().st_size > 0
