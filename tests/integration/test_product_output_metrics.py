import subprocess
from pathlib import Path

import pytest

from benchmarks.scripts.quality.product_output import run_metric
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


def test_metrics_write_stats_in_requested_directory(reference, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = Path("candidate's results: [set], 01; metrics")
    output.mkdir()
    for metric in ("psnr", "ssim"):
        evidence = run_metric(
            Path(reference.name),
            Path(reference.name),
            metric=metric,
            output_dir=output,
            expected_frames=12,
            root=tmp_path,
        )
        stats = output / f"{metric}.stats.log"
        assert evidence["stats_path"] == stats.as_posix()
        assert evidence["stats_sha256"] == sha256_file(stats)
        assert evidence["frames"] == len(stats.read_text().splitlines()) == 12
        assert not Path(stats.name).exists()
