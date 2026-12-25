"""Final MP4 comparison and visual crop generation."""

from __future__ import annotations

import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from benchmarks.scripts.contracts.manifest import ManifestContractError, artifact_path
from benchmarks.scripts.contracts.numbers import is_finite_number, is_integer
from benchmarks.scripts.contracts.repeatability import LumaMismatch
from benchmarks.scripts.runtime.environment import relative_artifact_path, sha256_file
from benchmarks.scripts.runtime.io import write_json

REPORT_SCHEMA_VERSION = 1
_CANDIDATE_DIRECTORIES = {"vs-mlrt": "vstrt", "TheAnimeScripter": "tas"}
_PSNR_PATTERN = re.compile(r"\baverage:(inf|[0-9]+(?:\.[0-9]+)?)")
_SSIM_PATTERN = re.compile(r"\bAll:([0-9]+(?:\.[0-9]+)?)")


class ProductOutputError(RuntimeError):
    """Raised when retained MP4 evidence cannot form a quality comparison."""


def product_rejection_conflict(report: dict[str, Any]) -> str | None:
    """Explain why a failed comparison cannot be attributed to an individual candidate."""
    reference = report["reference"]["output_sha256"]
    first, second = report["comparisons"]
    for row in (first, second):
        if row["status"] == "invalid" and row["output_sha256"] == reference:
            return f"Invalid {row['implementation']} MP4 is identical to the reference"
    if first["output_sha256"] != second["output_sha256"]:
        return None
    if first["status"] != second["status"]:
        return "Identical competitor MP4s have different verdicts"
    return (
        "Both competitors produced the same invalid MP4. This is a common product-path "
        "failure, not evidence against either candidate"
    )


@dataclass(frozen=True)
class ProductOutputThresholds:
    """Fixed acceptance thresholds for decoded product outputs."""

    psnr_min_db: float
    ssim_min: float

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ProductOutputThresholds:
        try:
            thresholds = cls(
                psnr_min_db=float(value["psnr_min_db"]),
                ssim_min=float(value["ssim_min"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProductOutputError(f"Invalid product-output thresholds: {exc}") from exc
        if (
            not math.isfinite(thresholds.psnr_min_db)
            or thresholds.psnr_min_db <= 0
            or not 0 < thresholds.ssim_min <= 1
        ):
            raise ProductOutputError("Invalid product-output threshold range")
        return thresholds

    def evaluate(self, metrics: dict[str, Any], *, frames: int) -> list[str]:
        """Distinguish malformed evidence from a genuine quality disqualification."""
        for name in ("psnr", "ssim"):
            metric = metrics.get(name)
            if (
                not isinstance(metric, dict)
                or not is_integer(metric.get("frames"))
                or metric["frames"] != frames
            ):
                raise ProductOutputError(f"Invalid {name} comparison frame count")
        psnr = metrics["psnr"]
        db = psnr.get("average_db")
        ssim = metrics["ssim"].get("all")
        if psnr.get("exact") is True and "average_db" in psnr and db is None and ssim == 1:
            db = math.inf
        elif psnr.get("exact") is not False or not is_finite_number(db):
            raise ProductOutputError("Invalid PSNR or exact-match representation")
        if not is_finite_number(ssim) or not -1 <= ssim <= 1:
            raise ProductOutputError("Invalid SSIM")
        errors = []
        if db < self.psnr_min_db:
            errors.append(f"PSNR must be >= {self.psnr_min_db:g} dB, got {db:g} dB")
        if ssim < self.ssim_min:
            errors.append(f"SSIM must be >= {self.ssim_min:g}, got {ssim:g}")
        return errors

    def as_dict(self) -> dict[str, float]:
        return {
            "psnr_min_db": self.psnr_min_db,
            "ssim_min": self.ssim_min,
        }


@dataclass(frozen=True)
class OutputEvidence:
    """One retained, validated output and its inference contract."""

    product: str
    workload_id: str
    variant: str
    frames: int
    encoder: dict[str, Any]
    input_sha256: str
    onnx_sha256: str
    engine_sha256: str
    output_path: Path
    output_sha256: str
    manifest_path: Path

    @classmethod
    def load(cls, manifest_path: Path, *, root: Path) -> OutputEvidence:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProductOutputError(f"Cannot read output manifest {manifest_path}: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ProductOutputError(f"Output manifest must be an object: {manifest_path}")
        if manifest.get("status") != "valid":
            raise ProductOutputError(f"Output run is not valid: {manifest_path}")
        if manifest.get("reproducibility", {}).get("publishable") is not True:
            raise ProductOutputError(f"Output run is not reproducible: {manifest_path}")
        validation = manifest.get("measured", {}).get("validation", {})
        if validation.get("valid") is not True:
            raise ProductOutputError(f"Output media validation failed: {manifest_path}")
        output = manifest.get("measured", {}).get("output")
        if not isinstance(output, dict):
            raise ProductOutputError(f"Output run did not retain its measured MP4: {manifest_path}")
        relative_path = output.get("path")
        if not isinstance(relative_path, str) or not relative_path:
            raise ProductOutputError(f"Output manifest has no MP4 path: {manifest_path}")
        output_path = (root / relative_path).resolve()
        if output_path != root and root not in output_path.parents:
            raise ProductOutputError("Retained MP4 path escapes the artifact root")
        if not output_path.is_file():
            raise ProductOutputError(f"Retained MP4 not found: {output_path}")
        output_sha256 = output.get("sha256")
        if output_sha256 != sha256_file(output_path):
            raise ProductOutputError(f"Retained MP4 SHA256 changed: {output_path}")

        assets = manifest.get("assets", {})
        parameters = manifest.get("parameters", {})
        try:
            evidence = cls(
                product=str(manifest["product"]),
                workload_id=str(manifest["workload_id"]),
                variant=str(manifest["variant"]),
                frames=int(parameters["frames"]),
                encoder=dict(parameters["encoder"]),
                input_sha256=str(assets["input"]["sha256"]),
                onnx_sha256=str(assets["onnx"]["sha256"]),
                engine_sha256=str(assets["engine"]["sha256"]),
                output_path=output_path,
                output_sha256=str(output_sha256),
                manifest_path=manifest_path,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProductOutputError(
                f"Output manifest contract is incomplete: {manifest_path}: {exc}"
            ) from exc
        return evidence


def validate_evidence_set(
    reference: OutputEvidence,
    candidates: list[OutputEvidence],
    *,
    expected_frames: int,
) -> None:
    """Require identical source/model/encoder contracts for all outputs."""
    if reference.product != "trtvideo":
        raise ProductOutputError("Product-output reference must be trtvideo")
    if reference.frames != expected_frames:
        raise ProductOutputError("Reference output does not contain canonical frames")
    expected_products = set(_CANDIDATE_DIRECTORIES)
    actual_products = {candidate.product for candidate in candidates}
    if actual_products != expected_products or len(candidates) != len(expected_products):
        raise ProductOutputError(
            "Product-output candidates must be exactly vs-mlrt and TheAnimeScripter"
        )
    for candidate in candidates:
        checks = {
            "workload": (candidate.workload_id, reference.workload_id),
            "variant": (candidate.variant, reference.variant),
            "frame count": (candidate.frames, expected_frames),
            "encoder": (candidate.encoder, reference.encoder),
            "input SHA256": (candidate.input_sha256, reference.input_sha256),
            "ONNX SHA256": (candidate.onnx_sha256, reference.onnx_sha256),
        }
        for label, (actual, expected) in checks.items():
            if actual != expected:
                raise ProductOutputError(f"{candidate.product} changed {label}")
        if candidate.product == "vs-mlrt" and (candidate.engine_sha256 != reference.engine_sha256):
            raise ProductOutputError("vs-mlrt changed the shared engine")


def build_metrics_command(reference: Path, candidate: Path) -> list[str]:
    """Decode each input once and feed the same frame pairs to both metrics."""
    filter_graph = (
        "[0:v]settb=AVTB,setpts=PTS-STARTPTS,split=2[rp][rs];"
        "[1:v]settb=AVTB,setpts=PTS-STARTPTS,split=2[cp][cs];"
        "[rp][cp]psnr=stats_file=psnr.stats.log:shortest=1[p];"
        "[rs][cs]ssim=stats_file=ssim.stats.log:shortest=1[s]"
    )
    return [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-loglevel",
        "info",
        "-i",
        str(reference.resolve()),
        "-i",
        str(candidate.resolve()),
        "-filter_complex",
        filter_graph,
        "-map",
        "[p]",
        "-map",
        "[s]",
        "-an",
        "-sn",
        "-dn",
        "-f",
        "null",
        "-",
    ]


def parse_metric_log(metric: str, value: str) -> dict[str, Any]:
    """Parse the final FFmpeg PSNR or SSIM summary."""
    pattern = _PSNR_PATTERN if metric == "psnr" else _SSIM_PATTERN
    matches = pattern.findall(value)
    if not matches:
        raise ProductOutputError(f"FFmpeg {metric} summary was not found")
    result = matches[-1]
    if metric == "psnr":
        exact = result == "inf"
        return {
            "exact": exact,
            "average_db": None if exact else float(result),
        }
    return {"all": float(result)}


def run_metrics(
    reference: Path,
    candidate: Path,
    *,
    output_dir: Path,
    expected_frames: int,
    root: Path,
) -> dict[str, dict[str, Any]]:
    """Retain separate per-frame evidence and a shared process log for each pair."""
    log_path = output_dir / "metrics.ffmpeg.log"
    with log_path.open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(
                build_metrics_command(reference, candidate),
                cwd=output_dir,
                stdout=subprocess.DEVNULL,
                stderr=log,
                text=True,
                check=False,
            )
        except OSError as exc:
            raise ProductOutputError(f"Cannot start FFmpeg metrics: {exc}") from exc
    if result.returncode != 0:
        raise ProductOutputError(f"FFmpeg metrics failed; see {log_path}")
    summaries = log_path.read_text(encoding="utf-8")
    log_sha256 = sha256_file(log_path)
    metrics = {}
    for metric in ("psnr", "ssim"):
        stats_path = output_dir / f"{metric}.stats.log"
        if not stats_path.is_file():
            raise ProductOutputError(f"FFmpeg {metric} did not create {stats_path}")
        with stats_path.open(encoding="utf-8") as stats:
            frame_count = sum(1 for line in stats if line.strip())
        if frame_count != expected_frames:
            raise ProductOutputError(
                f"FFmpeg {metric} compared {frame_count} frames, expected {expected_frames}"
            )
        metrics[metric] = {
            **parse_metric_log(metric, summaries),
            "frames": frame_count,
            "stats_path": relative_artifact_path(stats_path, root),
            "stats_sha256": sha256_file(stats_path),
            "ffmpeg_log": relative_artifact_path(log_path, root),
            "ffmpeg_log_sha256": log_sha256,
        }
    return metrics


def investigate_luma_mismatch(error: LumaMismatch, *, root: Path, directory: Path) -> str:
    """Diagnose a failed comparison outside the timer; metrics never waive the failure."""
    try:
        paths = []
        for record in error.outputs:
            if not isinstance(record, dict):
                raise ProductOutputError("Missing or invalid measured MP4 record")
            path = artifact_path(root.resolve(), record.get("path"), label="Measured MP4")
            if not path.is_file() or sha256_file(path) != record.get("sha256"):
                raise ProductOutputError(f"Missing or changed measured MP4: {path}")
            paths.append(path)
        # Repeated aggregation must not overwrite an earlier observation.
        output_dir = Path(mkdtemp(prefix="luma-mismatch-", dir=directory))
        metrics = run_metrics(
            paths[0], paths[1], output_dir=output_dir, expected_frames=error.frames, root=root
        )
        report = output_dir / "comparison.json"
        write_json(
            report,
            {
                "outputs": error.outputs,
                "different_frame_indices": error.differences,
                "metrics": metrics,
            },
        )
        return f"{error}; full and per-frame metrics: {relative_artifact_path(report, root)}"
    except (ManifestContractError, ProductOutputError, OSError) as exc:
        return f"{error}; cannot recheck retained outputs: {exc}"


def crop_geometry(
    crop: dict[str, Any],
    *,
    output_width: int,
    output_height: int,
) -> tuple[int, int, int, int]:
    """Resolve a normalized crop to an in-frame integer rectangle."""
    width = max(1, round(output_width * float(crop["width"])))
    height = max(1, round(output_height * float(crop["height"])))
    x = round(output_width * float(crop["x"]))
    y = round(output_height * float(crop["y"]))
    x = min(x, output_width - width)
    y = min(y, output_height - height)
    return x, y, width, height


def build_crop_command(
    input_path: Path,
    outputs: list[tuple[Path, int, tuple[int, int, int, int]]],
) -> list[str]:
    """Build one FFmpeg decode that emits every requested visual crop."""
    if not outputs:
        raise ProductOutputError("At least one visual crop is required")
    split_outputs = "".join(f"[split{index}]" for index in range(len(outputs)))
    filters = [f"[0:v]split={len(outputs)}{split_outputs}"]
    for index, (_, frame_index, geometry) in enumerate(outputs):
        x, y, width, height = geometry
        filters.append(
            f"[split{index}]select=eq(n\\,{frame_index}),"
            f"crop={width}:{height}:{x}:{y},setpts=PTS-STARTPTS[crop{index}]"
        )
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-filter_complex",
        ";".join(filters),
    ]
    for index, (path, _, _) in enumerate(outputs):
        command.extend(
            [
                "-map",
                f"[crop{index}]",
                "-frames:v",
                "1",
                "-c:v",
                "png",
                "-update",
                "1",
                str(path),
            ]
        )
    return command


def generate_visual_crops(
    evidence: OutputEvidence,
    *,
    output_dir: Path,
    frame_indices: list[int],
    crops: list[dict[str, Any]],
    output_width: int,
    output_height: int,
    root: Path,
) -> list[dict[str, Any]]:
    """Decode once and write the canonical crop matrix for one product."""
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    metadata = []
    for frame_index in frame_indices:
        for crop in crops:
            geometry = crop_geometry(
                crop,
                output_width=output_width,
                output_height=output_height,
            )
            path = output_dir / f"frame-{frame_index:06d}.{crop['name']}.png"
            outputs.append((path, frame_index, geometry))
            metadata.append((path, frame_index, crop["name"], geometry))
    command = build_crop_command(evidence.output_path, outputs)
    log_path = output_dir / "crops.ffmpeg.log"
    with log_path.open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(
                command,
                stdout=subprocess.DEVNULL,
                stderr=log,
                text=True,
                check=False,
            )
        except OSError as exc:
            raise ProductOutputError(f"Cannot start FFmpeg crop extraction: {exc}") from exc
    if result.returncode != 0:
        raise ProductOutputError(f"FFmpeg crop extraction failed; see {log_path}")

    artifacts = []
    for path, frame_index, crop_name, geometry in metadata:
        if not path.is_file() or path.stat().st_size <= 0:
            raise ProductOutputError(f"Visual crop was not created: {path}")
        artifacts.append(
            {
                "frame_index": frame_index,
                "crop": crop_name,
                "geometry": {
                    "x": geometry[0],
                    "y": geometry[1],
                    "width": geometry[2],
                    "height": geometry[3],
                },
                "path": relative_artifact_path(path, root),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return artifacts


def compare_product_outputs(
    reference_manifest: Path,
    candidate_manifests: list[Path],
    *,
    workload: dict[str, Any],
    variant: dict[str, Any],
    root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Compare retained final MP4 outputs and build a quality-gate report."""
    reference = OutputEvidence.load(reference_manifest, root=root)
    candidates = [
        OutputEvidence.load(manifest_path, root=root) for manifest_path in candidate_manifests
    ]
    quality = workload["quality"]["product_output"]
    frame_indices = list(quality["frame_indices"])
    thresholds = ProductOutputThresholds.from_dict(quality["thresholds"])
    validate_evidence_set(
        reference,
        candidates,
        expected_frames=int(workload["clip"]["frames"]),
    )
    if reference.workload_id != workload["id"] or reference.variant != variant["name"]:
        raise ProductOutputError("Retained outputs do not match the canonical workload variant")

    output_dir.mkdir(parents=True, exist_ok=True)
    crop_artifacts = {
        reference.product: generate_visual_crops(
            reference,
            output_dir=output_dir / "crops" / "trtvideo",
            frame_indices=frame_indices,
            crops=quality["crops"],
            output_width=int(variant["benchmark_output"]["width"]),
            output_height=int(variant["benchmark_output"]["height"]),
            root=root,
        )
    }
    comparisons = []
    report_errors: list[str] = []
    for candidate in candidates:
        candidate_key = _CANDIDATE_DIRECTORIES[candidate.product]
        candidate_dir = output_dir / candidate_key
        candidate_dir.mkdir(parents=True, exist_ok=True)
        metrics = run_metrics(
            reference.output_path,
            candidate.output_path,
            output_dir=candidate_dir,
            expected_frames=reference.frames,
            root=root,
        )
        errors = thresholds.evaluate(metrics, frames=reference.frames)
        crop_artifacts[candidate.product] = generate_visual_crops(
            candidate,
            output_dir=output_dir / "crops" / candidate_key,
            frame_indices=frame_indices,
            crops=quality["crops"],
            output_width=int(variant["benchmark_output"]["width"]),
            output_height=int(variant["benchmark_output"]["height"]),
            root=root,
        )
        comparisons.append(
            {
                "implementation": candidate.product,
                "engine_sha256": candidate.engine_sha256,
                "output_sha256": candidate.output_sha256,
                "run_manifest": relative_artifact_path(
                    candidate.manifest_path,
                    root,
                ),
                "run_manifest_sha256": sha256_file(candidate.manifest_path),
                "metrics": metrics,
                "status": "valid" if not errors else "invalid",
                "errors": errors,
            }
        )
        report_errors.extend(f"{candidate.product}: {error}" for error in errors)

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "document_type": "product-output-parity",
        "status": "valid" if not report_errors else "invalid",
        "publishable": not report_errors,
        "workload_id": reference.workload_id,
        "variant": reference.variant,
        "frame_indices": frame_indices,
        "thresholds": thresholds.as_dict(),
        "assets": {
            "input_sha256": reference.input_sha256,
            "onnx_sha256": reference.onnx_sha256,
        },
        "reference": {
            "implementation": reference.product,
            "engine_sha256": reference.engine_sha256,
            "output_sha256": reference.output_sha256,
            "run_manifest": relative_artifact_path(reference.manifest_path, root),
            "run_manifest_sha256": sha256_file(reference.manifest_path),
        },
        "comparisons": comparisons,
        "visual_crops": crop_artifacts,
        "errors": report_errors,
    }
