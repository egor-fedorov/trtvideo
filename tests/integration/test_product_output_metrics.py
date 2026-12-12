import json
import shutil
import subprocess
from pathlib import Path

import pytest

from benchmarks.scripts.contracts.benchmark import INCOMPLETE_MP4
from benchmarks.scripts.contracts.repeatability import LumaMismatch, verify_repeats
from benchmarks.scripts.quality.product_output import (
    ProductOutputError,
    compare_product_outputs,
    investigate_luma_mismatch,
    parse_metric_log,
    run_metrics,
)
from benchmarks.scripts.runtime.environment import sha256_file
from benchmarks.scripts.runtime.validation import OutputContract, probe_output, validate_output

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


def test_luma_check_locates_one_changed_frame_and_preserves_metrics(reference, tmp_path):
    changed = tmp_path / "changed.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(reference),
            "-vf",
            "drawbox=color=black:t=fill:enable='eq(n,2)'",
            "-c:v",
            "libx264",
            "-qp",
            "0",
            "-threads",
            "1",
            str(changed),
        ],
        check=True,
    )

    def run(path):
        probe, _, error = probe_output(path)
        assert error is None and probe["decoded_video_frames"] == 12
        return {
            "parameters": {"frames": 12},
            "measured": {
                "validation": {"observed": probe},
                "output": {"path": path.name, "sha256": sha256_file(path)},
            },
        }

    with pytest.raises(LumaMismatch) as caught:
        verify_repeats([run(reference), run(changed)], label="test")
    assert caught.value.differences == [2]
    result = investigate_luma_mismatch(caught.value, root=tmp_path, directory=tmp_path)
    assert "comparison.json" in result
    report_path = next(tmp_path.glob("luma-mismatch-*/comparison.json"))
    report = json.loads(report_path.read_text())
    assert report["different_frame_indices"] == [2]
    for metric in report["metrics"].values():
        assert metric["frames"] == 12
        assert len((tmp_path / metric["stats_path"]).read_text().splitlines()) == 12

    changed.write_bytes(b"replaced")
    assert "changed measured MP4" in investigate_luma_mismatch(
        caught.value, root=tmp_path, directory=tmp_path
    )
    assert json.loads(report_path.read_text()) == report


def test_unfinalized_mp4_is_reported_as_incomplete(reference):
    data = reference.read_bytes()
    moov = data.rindex(b"moov") - 4
    reference.write_bytes(data[:moov])
    validation = validate_output(reference, OutputContract(96, 64, "12", 12))
    assert not validation["valid"] and validation["errors"] == [INCOMPLETE_MP4]
    assert "moov atom not found" in validation["details"][0]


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


def test_second_profile_compares_original_controls_without_modifying_owner(reference, tmp_path):
    owner = tmp_path / "tas-cpu-ffmpeg/product-output"
    second = tmp_path / "tas-nvdec-nelux/product-output"
    workload = {
        "id": "test",
        "clip": {"frames": 12},
        "quality": {
            "product_output": {
                "thresholds": {"psnr_min_db": 35, "ssim_min": 0.95},
                "frame_indices": [0, 11],
                "crops": [{"name": "center", "width": 0.5, "height": 0.5, "x": 0.25, "y": 0.25}],
            }
        },
    }
    variant = {"name": "test", "benchmark_output": {"width": 96, "height": 64}}

    def retain(directory, key, product):
        run = directory / key / "run-01"
        run.mkdir(parents=True)
        output = run / "output.mp4"
        shutil.copyfile(reference, output)
        manifest = run / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "status": "valid",
                    "workload_id": "test",
                    "variant": "test",
                    "product": product,
                    "parameters": {"frames": 12, "encoder": {"codec": "h264"}},
                    "reproducibility": {"publishable": True},
                    "assets": {
                        name: {"sha256": str(i) * 64}
                        for i, name in enumerate(("input", "onnx", "engine"), 1)
                    },
                    "measured": {
                        "validation": {"valid": True},
                        "output": {
                            "path": str(output.relative_to(tmp_path)),
                            "sha256": sha256_file(output),
                        },
                    },
                }
            )
        )
        return manifest

    project = retain(owner, "trtvideo", "trtvideo")
    vs = retain(owner, "vstrt", "vs-mlrt")
    first_tas = retain(owner, "tas", "TheAnimeScripter")
    options = dict(workload=workload, variant=variant, root=tmp_path)
    first = compare_product_outputs(project, [vs, first_tas], output_dir=owner, **options)
    assert first["status"] == "valid"
    snapshot = {p: sha256_file(p) for p in owner.rglob("*") if p.is_file()}

    second_tas = retain(second, "tas", "TheAnimeScripter")
    report = compare_product_outputs(project, [vs, second_tas], output_dir=second, **options)
    assert report["status"] == "valid"
    assert {p: sha256_file(p) for p in owner.rglob("*") if p.is_file()} == snapshot
    records = [report["reference"], *report["comparisons"]]
    assert [tmp_path / r["run_manifest"] for r in records] == [project, vs, second_tas]
    assert not (second / "trtvideo/run-01").exists() and not (second / "vstrt/run-01").exists()
    for comparison in report["comparisons"]:
        for metric in comparison["metrics"].values():
            path = tmp_path / metric["stats_path"]
            assert path.is_relative_to(second) and sha256_file(path) == metric["stats_sha256"]
    for crops in report["visual_crops"].values():
        for crop in crops:
            path = tmp_path / crop["path"]
            assert path.is_relative_to(second) and sha256_file(path) == crop["sha256"]
