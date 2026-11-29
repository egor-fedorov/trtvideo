"""Run untimed smoke, negative controls, raw tensor and full product quality gates."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

from benchmarks.scripts.dynamic_shapes.build import WORKLOAD
from benchmarks.scripts.dynamic_shapes.contract import MODES, SIZES, sha, write
from benchmarks.scripts.quality.model_space import (
    TensorThresholds,
    compare_float32_tensors,
    evaluate_metrics,
)
from benchmarks.scripts.quality.product_output import run_metric
from benchmarks.scripts.runtime.process import run_logged
from trtvideo.benchmarking.validation import OutputContract, validate_output


def worker(engine: Path, clip: Path, output: Path, frames: int, bitrate: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "benchmarks.scripts.dynamic_shapes.worker",
        str(engine),
        str(clip),
        str(output),
        str(frames),
        str(bitrate),
    ]


def video_command(plans: Path, size: str, mode: str, directory: Path, frames: int) -> list[str]:
    variant = clip_variant(size)
    plan = f"A-{size}" if mode == "A" else mode
    return worker(
        plans / f"{plan}.engine",
        Path(variant["path"]),
        directory / "output.mp4",
        frames,
        variant["benchmark_output"]["bitrate_mbps"],
    )


def clip_variant(size):
    return next(
        v for v in json.loads(WORKLOAD.read_text())["clip"]["variants"] if v["name"] == size
    )


def check_output(directory: Path, size: str, frames: int) -> None:
    spec = clip_variant(size)["benchmark_output"]
    result = validate_output(
        directory / "output.mp4",
        OutputContract(
            width=spec["width"],
            height=spec["height"],
            fps="24/1",
            frames=frames,
            gop_frames=24,
            target_bitrate_mbps=spec["bitrate_mbps"] if frames == 1000 else None,
        ),
    )
    write(directory / "media.json", result)
    if not result["valid"]:
        raise ValueError(f"Invalid {directory} output: {result['errors']}")


def video(
    plans: Path, size: str, mode: str, directory: Path, frames: int, *, capture: bool = False
) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    command = video_command(plans, size, mode, directory, frames)
    if capture:
        command.append("--capture")
    result = run_logged(
        [command], directory / "stdout.log", directory / "stderr.log", label="video"
    )
    if result.returncode:
        raise RuntimeError(f"Worker failed: {directory}/stderr.log")
    check_output(directory, size, frames)


def negatives(plans: Path, directory: Path) -> None:
    directory.mkdir()
    output = directory / "previous.mp4"
    sentinel = b"previous output must survive a rejected job"
    output.write_bytes(sentinel)

    def reject(label, command, message):
        result = run_logged(
            [command], directory / f"{label}.stdout", directory / f"{label}.stderr", label=label
        )
        if (
            result.returncode == 0
            or message not in (directory / f"{label}.stderr").read_text()
            or output.read_bytes() != sentinel
        ):
            raise ValueError(f"Negative control did not fail atomically for {label}")

    for size in ("640x360", "2560x1440", "1280x1080", "1600x900"):
        clip = directory / f"{size}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=s={size}:r=24",
                "-frames:v",
                "3",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_range",
                "tv",
                str(clip),
            ],
            check=True,
        )
        for mode in ("B", "C"):
            reject(
                f"{size}-{mode}",
                worker(plans / f"{mode}.engine", clip, output, 3, 35),
                "Unsupported shape",
            )
    clip = Path(clip_variant("720p")["path"])
    stale = directory / "C.engine"
    shutil.copyfile(plans / "C.engine", stale)
    data = json.loads((plans / "C.engine.json").read_text())
    data["engine_sha256"] = "0" * 64
    write(Path(f"{stale}.json"), data)
    reject("stale-sidecar", worker(stale, clip, output, 3, 35), "Stale sidecar")
    reject(
        "public-static-contract",
        [
            "trtvideo",
            "--engine",
            str(plans / "B.engine"),
            "--input",
            str(clip),
            "--output",
            str(output),
            "--max-frames",
            "3",
        ],
        "static",
    )


def run_quality(plans: Path, directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=False)
    negatives(plans, directory / "rejected")
    workload = json.loads(WORKLOAD.read_text())
    limits = workload["quality"]["model_space"]["inference"]["output_thresholds"]
    tensor_limits = TensorThresholds.from_dict(limits, stage="output")
    product_limits = workload["quality"]["product_output"]["thresholds"]
    result = {}
    for size, (_, _, h, w) in SIZES.items():
        for mode in MODES:
            folder = directory / size / mode
            print(f"Quality: {size} {mode}", flush=True)
            video(plans, size, mode, folder / "smoke", 8)
            capture = folder / "capture"
            video(plans, size, mode, capture, 1000, capture=True)
            if mode == "A":
                continue
            ref = directory / size / "A" / "capture"
            frames = {}
            errors = []
            for index in workload["quality"]["model_space"]["frame_indices"]:
                suffix = f".frame-{index:06d}.f32"
                inp = "input" + suffix
                out = "output" + suffix
                for root in (ref, capture):
                    if (root / inp).stat().st_size != 3 * h * w * 4 or (
                        root / out
                    ).stat().st_size != 3 * 2 * h * 2 * w * 4:
                        raise ValueError(f"Truncated capture: {root}, {index}")
                identical = sha(ref / inp) == sha(capture / inp)
                if not identical:
                    errors.append(f"Frame {index}: different model inputs")
                metrics = compare_float32_tensors(ref / out, capture / out, shape=(3, 2 * h, 2 * w))
                errors.extend(
                    f"Frame {index}: {e}" for e in evaluate_metrics(metrics, tensor_limits)
                )
                frames[index] = {"identical_inputs": identical, **metrics}
            metrics = {
                key: run_metric(
                    ref / "output.mp4",
                    capture / "output.mp4",
                    metric=key,
                    output_dir=folder,
                    expected_frames=1000,
                    root=directory,
                )
                for key in ("psnr", "ssim")
            }
            if (
                not metrics["psnr"]["exact"]
                and metrics["psnr"]["average_db"] < product_limits["psnr_min_db"]
            ):
                errors.append("Product PSNR below threshold")
            if metrics["ssim"]["all"] < product_limits["ssim_min"]:
                errors.append("Product SSIM below threshold")
            result[f"{size}/{mode}"] = {
                "valid": not errors,
                "frames": frames,
                **metrics,
                "errors": errors,
            }
            write(directory / "quality.json", result)
    return result
