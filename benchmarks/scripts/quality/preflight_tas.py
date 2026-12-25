"""Preflight all TAS I/O paths before spending GPU time on tuning (host Python 3.10)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.scripts.contracts.engine import (
    load_engine_contract,
    validate_static_engine_contract,
)
from benchmarks.scripts.contracts.manifest import (
    artifact_path,
    clean_build_flag,
    execution_profile,
    hardware_environment,
    load_json,
    sdr_conversion,
    validate_media_counts,
    validate_sdr_conversion,
    validate_tas_execution,
)
from benchmarks.scripts.contracts.numbers import is_integer
from benchmarks.scripts.quality.model_space import (
    CaptureManifest,
    TensorThresholds,
    evaluate_metrics,
    output_matches_digests,
)
from benchmarks.scripts.quality.product_output import (
    OutputEvidence,
    ProductOutputThresholds,
    product_rejection_conflict,
)
from benchmarks.scripts.runtime.environment import probe_hardware_environment, sha256_file
from benchmarks.scripts.workflow import operations
from benchmarks.scripts.workloads.manifest import (
    find_clip_variant,
    find_model_variant,
    load_manifest,
)
from trtvideo.video.nvcodec.encoder import NvencCbrContract, gop_size_for_one_second

PROFILES = {
    f"tas-{decode}-{writer}": {
        "execution_profile": "tuned",
        "decode_method": decode,
        "writer": writer,
        "cuda_graph": True,
    }
    for decode in ("cpu", "nvdec")
    for writer in ("ffmpeg", "nelux")
}
VSTRT_PROFILE = {
    "execution_profile": "tuned",
    "vspipe_requests": "auto",
    "num_streams": 1,
    "vapoursynth_threads": "auto",
    "cuda_graph": False,
}
VSTRT_ARGS = "--requests auto --num-streams 1 --vs-threads auto --no-cuda-graph"
PRODUCTS = {"trtvideo": "trtvideo", "vstrt": "vs-mlrt", "tas": "TheAnimeScripter"}


class PreflightError(RuntimeError):
    """Infrastructure or stale evidence must stop the search, not disqualify a model."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PreflightError(message)


def _path(root: Path, value: str | Path) -> Path:
    return artifact_path(root, str(value), label="Preflight path")


def _record(path: Path, root: Path) -> dict[str, str]:
    path = _path(root, path)
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}


def _verify_record(record: dict[str, Any], root: Path) -> Path:
    path = _path(root, record["path"])
    _require(sha256_file(path) == record["sha256"], f"Preflight evidence SHA256 changed: {path}")
    return path


def _immutable_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation leaves old evidence intact, including after an interrupted write.
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _revision(root: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _image_id(reference: str) -> str:
    image_id = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", reference],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    _require(bool(image_id), f"Docker image identity is missing: {reference}")
    return image_id


def _current_environment(images: dict[str, Any], gpu_id: int) -> dict[str, Any]:
    try:
        return probe_hardware_environment(image_id=images["trtvideo"]["id"], gpu_id=gpu_id)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        raise PreflightError(f"Cannot verify preflight hardware environment: {exc}") from exc


def build_preflight_identity(
    *, root: Path, manifest: Path, variant: str, engine: Path, tas_engine: Path, gpu_id: int
) -> dict[str, Any]:
    """Bind reusable preflight to source/assets/images and the live hardware contract."""
    root = root.resolve()
    _require(gpu_id >= 0, "GPU id must be non-negative")
    manifest = _path(root, manifest)
    workload = load_manifest(manifest)
    metadata_path = root / "benchmarks/implementations.json"
    metadata = load_json(metadata_path)["implementations"]
    onnx = _path(root, find_model_variant(workload, variant)["fp16_path"])
    files = {
        "workload_manifest": manifest,
        "input": _path(root, find_clip_variant(workload, variant)["path"]),
        "onnx": onnx,
        "engine": _path(root, engine),
        "tas_engine": _path(root, tas_engine),
        "implementations": metadata_path,
        "adapter_runtime": root / "benchmarks/scripts/runners/tas_runtime.py",
        "adapter_process": root / "benchmarks/scripts/runners/tas_process.py",
    }
    adapter = hashlib.sha256()
    for name in ("adapter_runtime", "adapter_process"):
        adapter.update(files[name].name.encode("ascii"))
        adapter.update(files[name].read_bytes())
    for name in ("engine", "tas_engine"):
        sidecar, sidecar_path = load_engine_contract(files[name])
        validate_static_engine_contract(sidecar, workload, variant, onnx)
        files[f"{name}_manifest"] = sidecar_path
        if name == "tas_engine":
            _require(
                sidecar.get("adapter_sha256") == adapter.hexdigest(), "TAS engine adapter changed"
            )
            _require(
                sidecar.get("tas_revision") == metadata["tas"]["source_revision"],
                "TAS engine upstream revision changed",
            )
    references = {
        "trtvideo": metadata["trtexec"]["image"],
        "vstrt": metadata["vstrt"]["image"],
        "tas": metadata["tas"]["image"],
    }
    images = {key: {"reference": ref, "id": _image_id(ref)} for key, ref in references.items()}
    return {
        "workload_id": workload["id"],
        "variant": variant,
        "gpu_id": gpu_id,
        "environment": _current_environment(images, gpu_id),
        "repository_revision": _revision(root),
        "tas_revision": metadata["tas"]["source_revision"],
        "adapter_sha256": adapter.hexdigest(),
        "files": {key: _record(path, root) for key, path in files.items()},
        "images": images,
    }


def _expected_profile(
    implementation: str, profile: dict[str, Any], vstrt_profile: dict[str, Any] = VSTRT_PROFILE
) -> dict[str, Any]:
    if implementation == "trtvideo":
        return {"execution_profile": "tuned", "cuda_graph": False}
    return vstrt_profile if implementation == "vstrt" else profile


def _capture(
    path: Path,
    *,
    implementation: str,
    identity: dict[str, Any],
    profile: dict[str, Any],
    scope: str,
    vstrt_profile: dict[str, Any] = VSTRT_PROFILE,
) -> CaptureManifest:
    capture = CaptureManifest.load(path)
    if implementation == "tas":
        execution_profile(capture.execution_profile)
    expected_engine = "tas_engine" if implementation == "tas" else "engine"
    expected_profile = _expected_profile(implementation, profile, vstrt_profile)
    if implementation == "trtvideo":
        conversion = validate_sdr_conversion(capture.execution_profile.get("sdr_conversion"))
        expected_profile = {**expected_profile, "sdr_conversion": conversion}
    checks = {
        "implementation": (capture.implementation, PRODUCTS[implementation]),
        "scope": (capture.capture_scope, scope),
        "workload": (capture.workload_id, identity["workload_id"]),
        "variant": (capture.variant, identity["variant"]),
        "input": (capture.input_sha256, identity["files"]["input"]["sha256"]),
        "ONNX": (capture.onnx_sha256, identity["files"]["onnx"]["sha256"]),
        "engine": (capture.engine_sha256, identity["files"][expected_engine]["sha256"]),
        "image": (capture.image["id"], identity["images"][implementation]["id"]),
        "revision": (capture.image["repository_revision"], identity["repository_revision"]),
        "profile": (capture.execution_profile, expected_profile),
    }
    for label, (actual, expected) in checks.items():
        _require(actual == expected, f"{path}: capture {label} changed")
    return capture


def _comparison_set(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    comparisons = report["comparisons"]
    _require(isinstance(comparisons, list), "Quality comparisons must be an array")
    result = {item["implementation"]: item for item in comparisons}
    _require(
        len(comparisons) == 2 and set(result) == {"vs-mlrt", "TheAnimeScripter"},
        "Quality comparison set changed",
    )
    return result


def _report_scope(
    report: dict[str, Any], identity: dict[str, Any], workload: dict[str, Any], *, tensor: bool
) -> None:
    checks = {
        "workload_id": identity["workload_id"],
        "variant": identity["variant"],
        "frame_indices": workload["quality"]["model_space" if tensor else "product_output"][
            "frame_indices"
        ],
    }
    for key, expected in checks.items():
        _require(report.get(key) == expected, f"Quality report changed {key}")
    for name in ("input", "onnx"):
        _require(
            report["assets"][f"{name}_sha256"] == identity["files"][name]["sha256"],
            f"Quality report changed {name} SHA256",
        )


def _tensor_gate(
    directory: Path,
    identity: dict[str, Any],
    profile: dict[str, Any],
    workload: dict[str, Any],
    *,
    preprocessing: bool,
    vstrt_profile: dict[str, Any] = VSTRT_PROFILE,
    controls: Path | None = None,
) -> list[str]:
    name = "preprocessing-diagnostic" if preprocessing else "inference-parity"
    report = load_json(directory / f"{name}.json")
    _require(report.get("document_type") == name, f"Wrong {name} document type")
    _report_scope(report, identity, workload, tensor=True)
    _require(report.get("execution_profile") == "tuned", "Tensor report profile changed")
    _require(
        report.get("contract_version") == workload["quality"]["model_space"]["contract_version"],
        "Tensor report contract changed",
    )
    _require(report.get("acceptance_gate") is (not preprocessing), "Tensor acceptance role changed")
    reference_path = (controls or directory) / "production/trtvideo/manifest.json"
    reference = _capture(
        reference_path,
        implementation="trtvideo",
        identity=identity,
        profile=profile,
        scope="production-reference",
        vstrt_profile=vstrt_profile,
    )
    model = find_model_variant(workload, identity["variant"])
    output = find_clip_variant(workload, identity["variant"])["benchmark_output"]
    shapes = {
        "input": (3, model["input_height"], model["input_width"]),
        "output": (3, output["height"], output["width"]),
    }
    indices = workload["quality"]["model_space"]["frame_indices"]
    _require(
        set(reference.artifact_map()) == {(stage, index) for stage in shapes for index in indices}
        and all(item.shape == shapes[item.stage] for item in reference.artifacts),
        "Reference tensor shape/frame set differs from workload",
    )
    _require(
        report["reference"]["capture_manifest_sha256"] == sha256_file(reference_path)
        and report["reference"].get("execution_profile") == reference.execution_profile,
        "Reference capture changed",
    )
    comparisons = _comparison_set(report)
    failures: list[str] = []
    for implementation in ("vstrt", "tas"):
        path = (
            ((controls or directory) if implementation == "vstrt" else directory)
            / ("production" if preprocessing else "inference")
            / implementation
            / "manifest.json"
        )
        capture = _capture(
            path,
            implementation=implementation,
            identity=identity,
            profile=profile,
            scope="production-preprocessing" if preprocessing else "shared-input-inference",
            vstrt_profile=vstrt_profile,
        )
        comparison = comparisons[PRODUCTS[implementation]]
        for key, value in {
            "capture_manifest_sha256": sha256_file(path),
            "engine_sha256": capture.engine_sha256,
            "execution_profile": capture.execution_profile,
            "image": capture.image,
        }.items():
            _require(comparison.get(key) == value, f"{name}: {implementation} {key} changed")
        if preprocessing:
            _require(
                set(capture.artifact_map()) == {("input", index) for index in indices}
                and all(item.shape == shapes["input"] for item in capture.artifacts),
                "Preprocessing tensor set changed",
            )
            _require(
                comparison.get("status") == "complete" and not comparison.get("errors"),
                "Preprocessing infrastructure failure",
            )
            continue
        reference_hash = sha256_file(reference_path)
        _require(
            capture.canonical_input_manifest_sha256 == reference_hash
            and comparison.get("canonical_input_manifest_sha256") == reference_hash
            and report["assets"].get("canonical_input_manifest_sha256") == reference_hash,
            "Shared-input source changed",
        )
        reference_tensors = reference.artifact_map()
        candidate_tensors = capture.artifact_map()
        _require(set(reference_tensors) == set(candidate_tensors), "Tensor set changed")
        tensors = comparison["tensors"]
        _require(
            len(tensors) == len(reference_tensors)
            and {(item["stage"], item["frame_index"]) for item in tensors}
            == set(reference_tensors),
            "Inference tensor evidence is incomplete",
        )
        thresholds = TensorThresholds.from_dict(
            workload["quality"]["model_space"]["inference"]["output_thresholds"], stage="output"
        )
        _require(
            report.get("thresholds") == {"output": thresholds.as_dict()},
            "Inference thresholds changed",
        )
        errors: list[str] = []
        for tensor in tensors:
            tensor_key = (tensor["stage"], tensor["frame_index"])
            _require(
                candidate_tensors[tensor_key].shape == reference_tensors[tensor_key].shape,
                "Tensor shape changed",
            )
            if tensor_key[0] == "input":
                _require(
                    candidate_tensors[tensor_key].sha256 == reference_tensors[tensor_key].sha256,
                    "Shared-input tensor differs",
                )
                expected_errors: list[str] = []
            else:
                expected_errors = evaluate_metrics(tensor["metrics"], thresholds)
                _require(
                    output_matches_digests(
                        tensor["metrics"],
                        reference_tensors[tensor_key],
                        candidate_tensors[tensor_key],
                    ),
                    f"{implementation} output frame {tensor_key[1]} "
                    "metrics contradict capture digests",
                )
            _require(
                tensor.get("errors") == expected_errors,
                "Inference tensor errors contradict metrics",
            )
            _require(
                tensor.get("status") == ("invalid" if expected_errors else "valid"),
                "Inference tensor status contradicts metrics",
            )
            errors.extend(
                f"{tensor_key[0]} frame {tensor_key[1]}: {error}" for error in expected_errors
            )
        _require(
            comparison.get("errors") == errors, "Inference errors include an infrastructure failure"
        )
        _require(
            comparison.get("status") == ("invalid" if errors else "valid"),
            "Inference comparison status changed",
        )
        _require(not errors or implementation == "tas", "vs-mlrt inference control failed")
        failures.extend(errors)
    expected_status = "complete" if preprocessing else ("invalid" if failures else "valid")
    _require(report.get("status") == expected_status, f"{name} status contradicts comparisons")
    _require(report.get("publishable") is (not failures), f"{name} publication status changed")
    _require(
        report.get("errors") == [f"TheAnimeScripter: {error}" for error in failures],
        f"{name} has unaccounted errors",
    )
    return failures


def _product_gate(
    directory: Path,
    root: Path,
    identity: dict[str, Any],
    profile: dict[str, Any],
    workload: dict[str, Any],
    *,
    vstrt_profile: dict[str, Any] = VSTRT_PROFILE,
    controls: Path | None = None,
    tensor_controls: Path,
) -> list[str]:
    report = load_json(directory / "product-output-parity.json")
    _require(report.get("document_type") == "product-output-parity", "Wrong product gate document")
    _report_scope(report, identity, workload, tensor=False)
    thresholds = workload["quality"]["product_output"]["thresholds"]
    _require(report.get("thresholds") == thresholds, "Product-output thresholds changed")
    comparisons = _comparison_set(report)
    output = find_clip_variant(workload, identity["variant"])["benchmark_output"]
    encoder = NvencCbrContract(
        bitrate_bps=int(output["bitrate_mbps"] * 1_000_000),
        gop_frames=gop_size_for_one_second(workload["clip"]["fps"]),
    ).as_dict()
    failures: list[str] = []
    for implementation, product in PRODUCTS.items():
        source = (controls or directory) if implementation != "tas" else directory
        path = source / implementation / "run-01/manifest.json"
        evidence = OutputEvidence.load(path, root=root)
        _require(evidence.encoder == encoder, "Product-output encoder contract changed")
        manifest = load_json(path)
        nvml = manifest.get("measured", {}).get("metrics", {}).get("nvml")
        if controls is not None:
            _require(isinstance(nvml, dict), f"Missing product-output NVML evidence: {path}")
            _require(
                manifest["parameters"].get("warmup_frames")
                == workload["benchmark"]["warmup_frames"],
                f"Product-output warmup changed: {path}",
            )
            if implementation == "trtvideo":
                _require(
                    manifest["parameters"].get("cuda_graph") is False, "Project CUDA Graph changed"
                )
        _require(
            not manifest.get("errors")
            and (nvml is None or (nvml.get("valid") is True and not nvml.get("errors"))),
            f"Invalid product-output measurement: {path}",
        )
        _require(
            hardware_environment(manifest["environment"]) == identity["environment"],
            f"Product-output hardware environment changed: {path}",
        )
        image = manifest["environment"]["image"]
        _require(
            image.get("id") == identity["images"][implementation]["id"]
            and image.get("repository_revision") == identity["repository_revision"]
            and clean_build_flag(image.get("source_dirty")),
            "Product-output source/image identity changed",
        )
        if implementation == "trtvideo":
            reference = load_json(tensor_controls / "production/trtvideo/manifest.json")
            _require(
                sdr_conversion(manifest) == reference["execution_profile"].get("sdr_conversion"),
                "Product-output SDR conversion differs from tensor capture",
            )
        else:
            _require(
                execution_profile(manifest["parameters"])
                == _expected_profile(implementation, profile, vstrt_profile),
                "Product-output execution profile changed",
            )
        validate_media_counts(manifest, frames=workload["clip"]["frames"])
        if implementation == "tas":
            validate_tas_execution(manifest)
            native = manifest["measured"]["validation"]["runtime_evidence"]
            _require(
                native["source_revision"] == identity["tas_revision"]
                and native["adapter_sha256"] == identity["adapter_sha256"],
                "Product-output TAS runtime changed",
            )
        expected_engine = "tas_engine" if implementation == "tas" else "engine"
        _require(
            evidence.product == product
            and evidence.workload_id == identity["workload_id"]
            and evidence.variant == identity["variant"]
            and evidence.frames == workload["clip"]["frames"]
            and evidence.input_sha256 == identity["files"]["input"]["sha256"]
            and evidence.onnx_sha256 == identity["files"]["onnx"]["sha256"]
            and evidence.engine_sha256 == identity["files"][expected_engine]["sha256"],
            "Product-output run identity changed",
        )
        entry = report["reference"] if implementation == "trtvideo" else comparisons[product]
        _require(
            _verify_record(
                {"path": entry["run_manifest"], "sha256": entry["run_manifest_sha256"]}, root
            )
            == path,
            "Product gate references another run",
        )
        _require(
            entry["engine_sha256"] == evidence.engine_sha256
            and entry["output_sha256"] == evidence.output_sha256,
            "Product gate artifact identity changed",
        )
        if implementation == "trtvideo":
            continue
        metrics = entry["metrics"]
        for metric in metrics.values():
            for path_key, hash_key in (
                ("stats_path", "stats_sha256"),
                ("ffmpeg_log", "ffmpeg_log_sha256"),
            ):
                _verify_record({"path": metric[path_key], "sha256": metric[hash_key]}, root)
        errors = ProductOutputThresholds.from_dict(thresholds).evaluate(
            metrics, frames=evidence.frames
        )
        _require(
            entry.get("errors") == errors
            and entry.get("status") == ("invalid" if errors else "valid"),
            "Product-output errors/status contradict metrics",
        )
        _require(not errors or implementation == "tas", "vs-mlrt product-output control failed")
        failures.extend(errors)
    crops = report["visual_crops"]
    _require(set(crops) == set(PRODUCTS.values()), "Product-output visual crop set changed")
    crop_keys = {
        (index, crop["name"])
        for index in workload["quality"]["product_output"]["frame_indices"]
        for crop in workload["quality"]["product_output"]["crops"]
    }
    for product_crops in crops.values():
        _require(
            len(product_crops) == len(crop_keys)
            and {(item["frame_index"], item["crop"]) for item in product_crops} == crop_keys,
            "Product-output visual crop set is incomplete",
        )
        for crop in product_crops:
            _verify_record(crop, root)
    _require(
        report.get("status") == ("invalid" if failures else "valid"),
        "Product gate status contradicts metrics",
    )
    _require(report.get("publishable") is (not failures), "Product gate publication status changed")
    _require(
        report.get("errors") == [f"TheAnimeScripter: {error}" for error in failures],
        "Product gate has unaccounted errors",
    )
    if failures and (conflict := product_rejection_conflict(report)):
        raise PreflightError(conflict)
    return failures


def verify_winner_stage(
    directory: Path,
    *,
    tensor: bool,
    root: Path,
    workload: dict[str, Any],
    identity: dict[str, Any],
    vstrt_profile: dict[str, Any],
    tas_profile: dict[str, Any],
) -> None:
    """Apply the preflight evidence contract to the selected pair, not the preflight control."""
    if tensor:
        _tensor_gate(
            directory,
            identity,
            tas_profile,
            workload,
            preprocessing=True,
            vstrt_profile=vstrt_profile,
        )
        failures = _tensor_gate(
            directory,
            identity,
            tas_profile,
            workload,
            preprocessing=False,
            vstrt_profile=vstrt_profile,
        )
    else:
        failures = _product_gate(
            directory,
            root,
            identity,
            tas_profile,
            workload,
            vstrt_profile=vstrt_profile,
            tensor_controls=directory.parent / "tensor-quality",
        )
    _require(
        not failures, f"Winning quality command reported success despite failed metrics: {failures}"
    )


def _control_sources(profiles: dict[str, Any]) -> dict[str, Any]:
    """Only earlier, fully verified profiles can own controls for this session."""
    sources: dict[str, dict[str, str]] = {}
    for profile in profiles.values():
        sources.setdefault("tensor-quality", profile["result"])
        if "product_output" in profile["evidence"]:
            sources.setdefault("product-output", profile["result"])
    return sources


def _used_controls(sources: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        stage: owner
        for stage, owner in sources.items()
        if stage != "product-output" or "product_output" in evidence
    }


def _control_directory(directory: Path, sources: dict[str, Any], root: Path) -> Path:
    record = sources.get(directory.name)
    if record is None:
        return directory
    return _verify_record(record, root).parent / directory.name


def _verified_control(
    stage: str, profiles: dict[str, Any], sources: dict[str, Any], root: Path
) -> str:
    if stage not in sources:
        return ""
    receipt = _verify_record(sources[stage], root)
    owner = profiles[receipt.parent.name]
    directory = (receipt.parent / stage).relative_to(root)
    captures = (
        ("production/trtvideo", "production/vstrt", "inference/vstrt")
        if stage == "tensor-quality"
        else ("trtvideo/run-01", "vstrt/run-01")
    )
    prefixes = tuple(f"{directory}/{capture}/" for capture in captures)
    for record in owner["artifacts"]:
        if record["path"].startswith(prefixes):
            _verify_record(record, root)
    return directory.as_posix()


def _profile_result(
    directory: Path,
    *,
    root: Path,
    identity: dict[str, Any],
    candidate_id: str,
    returncode: int,
    sources: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _require(
        returncode in {0, 2}, f"Quality command failed with infrastructure exit code {returncode}"
    )
    profile = PROFILES[candidate_id]
    workload = load_manifest(_verify_record(identity["files"]["workload_manifest"], root))
    tensor_dir = directory / "tensor-quality"
    product_dir = directory / "product-output"
    # Even a saved inference failure must never hide a later invalid media/NVML run.
    for path in directory.glob("**/run-*/manifest.json"):
        run = load_json(path)
        _require(
            run.get("status") == "valid" and not run.get("errors"),
            f"Invalid quality run: {path}: {run.get('errors')}",
        )
        nvml = run.get("measured", {}).get("metrics", {}).get("nvml")
        if nvml is not None:
            _require(
                nvml.get("valid") is True and not nvml.get("errors"),
                f"Invalid quality NVML evidence: {path}: {nvml.get('errors')}",
            )
    tensor_controls = _control_directory(tensor_dir, sources or {}, root)
    _tensor_gate(
        tensor_dir, identity, profile, workload, preprocessing=True, controls=tensor_controls
    )
    failures = _tensor_gate(
        tensor_dir, identity, profile, workload, preprocessing=False, controls=tensor_controls
    )
    evidence_paths = {
        "preprocessing": tensor_dir / "preprocessing-diagnostic.json",
        "inference": tensor_dir / "inference-parity.json",
    }
    if not failures or (product_dir / "product-output-parity.json").exists():
        product_controls = (
            _control_directory(product_dir, sources, root) if sources is not None else None
        )
        failures.extend(
            _product_gate(
                product_dir,
                root,
                identity,
                profile,
                workload,
                controls=product_controls,
                tensor_controls=tensor_controls,
            )
        )
        evidence_paths["product_output"] = product_dir / "product-output-parity.json"
    _require(
        returncode == (2 if failures else 0), "Quality command exit code contradicts its reports"
    )
    return {
        "schema_version": 1 if sources is None else 2,
        **(
            {"control_sources": _used_controls(sources, evidence_paths)}
            if sources is not None
            else {}
        ),
        "candidate_id": candidate_id,
        "execution_profile": profile,
        "identity": identity,
        "status": "disqualified" if failures else "valid",
        "errors": failures,
        "returncode": returncode,
        "evidence": {key: _record(path, root) for key, path in evidence_paths.items()},
        "artifacts": [
            _record(path, root)
            for path in sorted(directory.rglob("*"))
            if path.is_file() and path != directory / "result.json"
        ],
    }


def _load_profile(
    path: Path,
    *,
    root: Path,
    identity: dict[str, Any],
    candidate_id: str,
    sources: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = load_json(path)
    _require(result.get("identity") == identity, f"Stale preflight profile: {candidate_id}")
    for record in result["artifacts"]:
        _verify_record(record, root)
    expected = _profile_result(
        path.parent,
        root=root,
        identity=identity,
        candidate_id=candidate_id,
        returncode=result["returncode"],
        sources=sources,
    )
    _require(result == expected, f"Preflight profile evidence changed: {candidate_id}")
    return {**result, "result": _record(path, root)}


def validate_preflight_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Validate portable summary invariants before live replay or offline publication."""
    version = report.get("schema_version")
    _require(
        is_integer(version)
        and version in (1, 2)
        and report.get("document_type") == "tas-quality-preflight",
        "Unsupported TAS preflight report",
    )
    identity = report.get("identity")
    if not isinstance(identity, dict) or not isinstance(identity.get("environment"), dict):
        raise PreflightError("Preflight has no hardware environment")
    profiles = report.get("profiles")
    if not isinstance(profiles, dict) or set(profiles) != set(PROFILES):
        raise PreflightError("TAS preflight profile set is incomplete")
    checked: dict[str, Any] = {}
    eligible = []
    for candidate_id, expected in PROFILES.items():
        profile = profiles[candidate_id]
        _require(
            isinstance(profile, dict)
            and is_integer(profile.get("schema_version"))
            and profile["schema_version"] == version
            and profile.get("candidate_id") == candidate_id
            and profile.get("execution_profile") == expected
            and profile.get("identity") == identity
            and isinstance(profile.get("result"), dict)
            and profile.get("status") in ("valid", "disqualified"),
            f"Preflight profile summary changed: {candidate_id}",
        )
        valid = profile["status"] == "valid"
        if valid:
            eligible.append(candidate_id)
        evidence = profile.get("evidence")
        _require(
            is_integer(profile.get("returncode"))
            and profile["returncode"] == (0 if valid else 2)
            and isinstance(profile.get("errors"), list)
            and bool(profile["errors"]) != valid
            and isinstance(evidence, dict)
            and {"preprocessing", "inference"} <= evidence.keys()
            and ("product_output" in evidence or not valid),
            f"Preflight profile outcome changed: {candidate_id}",
        )
        if version == 2:
            _require(
                profile.get("control_sources")
                == _used_controls(_control_sources(checked), evidence),
                f"Preflight control source changed: {candidate_id}",
            )
        checked[candidate_id] = profile
    _require(report.get("eligible_candidates") == eligible, "Preflight eligibility changed")
    _require(
        report.get("status") == ("valid" if eligible else "invalid"), "Preflight status changed"
    )
    return identity


def _load_preflight_report(
    path: Path,
    *,
    root: Path,
    expected_identity: dict[str, Any] | None = None,
    gpu_id: int | None = None,
) -> dict[str, Any]:
    """Validate hashed preflight evidence before using its eligible/disqualified profiles."""
    root = root.resolve()
    path = _path(root, path)
    report = load_json(path)
    identity = validate_preflight_summary(report)
    hardware = hardware_environment(identity["environment"])
    if expected_identity is not None:
        _require(identity == expected_identity, "Stale TAS preflight identity")
    for record in identity["files"].values():
        _verify_record(record, root)
    _require(
        identity["repository_revision"] == _revision(root), "Preflight repository revision changed"
    )
    if expected_identity is None:
        for image in identity["images"].values():
            _require(_image_id(image["reference"]) == image["id"], "Preflight Docker image changed")
    if gpu_id is not None:
        _require(identity["gpu_id"] == gpu_id, "Preflight GPU id changed")
        _require(
            hardware == _current_environment(identity["images"], gpu_id),
            "Preflight hardware environment changed; start a fresh preflight and sweep",
        )
    profiles = report["profiles"]
    verified: dict[str, Any] = {}
    for candidate_id in PROFILES:
        profile = profiles[candidate_id]
        result_path = _verify_record(profile["result"], root)
        expected_path = path.parent / candidate_id / "result.json"
        _require(result_path == expected_path, "Preflight profile path changed")
        expected = _load_profile(
            result_path,
            root=root,
            identity=identity,
            candidate_id=candidate_id,
            sources=_control_sources(verified) if report["schema_version"] == 2 else None,
        )
        _require(profile == expected, f"Preflight profile summary changed: {candidate_id}")
        verified[candidate_id] = expected
    return report


def load_preflight_report(
    path: Path,
    *,
    root: Path,
    expected_identity: dict[str, Any] | None = None,
    gpu_id: int | None = None,
) -> dict[str, Any]:
    """Verify recorded evidence; supplying gpu_id also checks live hardware before execution."""
    try:
        return _load_preflight_report(
            path, root=root, expected_identity=expected_identity, gpu_id=gpu_id
        )
    except PreflightError:
        raise
    except (
        RuntimeError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        raise PreflightError(f"Cannot validate TAS preflight evidence: {exc}") from exc


@dataclass(frozen=True)
class PreflightOptions:
    root: Path
    manifest: Path
    variant: str
    engine: Path
    tas_engine: Path
    gpu_id: int = 0
    output_dir: Path | None = None


def run_preflight(args: PreflightOptions) -> dict[str, Any]:
    """Run every I/O configuration; reuse only immutable, verified completed profiles."""
    root = Path(args.root).resolve()
    manifest = _path(root, args.manifest)
    identity = build_preflight_identity(
        root=root,
        manifest=manifest,
        variant=args.variant,
        engine=Path(args.engine),
        tas_engine=Path(args.tas_engine),
        gpu_id=args.gpu_id,
    )
    output = _path(
        root,
        args.output_dir
        or (
            f"artefacts/benchmarks/comparative/tuning/{manifest.stem}-{args.variant}/tas-preflight"
        ),
    )
    _require(
        root / "artefacts" in output.parents,
        "Preflight output must be under artefacts for Docker mounts",
    )
    report_path = output / "preflight.json"
    if report_path.exists():
        return load_preflight_report(report_path, root=root, expected_identity=identity)
    config_path = output / "preflight.config.json"
    config = {"schema_version": 2, "identity": identity, "profiles": PROFILES}
    if config_path.exists():
        _require(
            load_json(config_path) == config,
            "Stale preflight configuration; use another output directory",
        )
    else:
        _require(
            not output.exists() or not any(output.iterdir()),
            "Preflight output contains partial evidence without a config",
        )
        _immutable_json(config_path, config)
    workload = load_manifest(manifest)
    profiles: dict[str, Any] = {}
    for index, (candidate_id, profile) in enumerate(PROFILES.items(), 1):
        directory = output / candidate_id
        result_path = directory / "result.json"
        sources = _control_sources(profiles)
        print(f"[TAS preflight {index}/4] {candidate_id}", flush=True)
        if not result_path.exists():
            _require(
                not directory.exists() or not any(directory.iterdir()),
                f"Partial preflight evidence must be archived before retrying: {directory}",
            )
            job = operations.Job(
                manifest.relative_to(root).as_posix(),
                args.variant,
                identity["files"]["engine"]["path"],
                identity["files"]["tas_engine"]["path"],
                gpu_id=args.gpu_id,
                profile="tuned",
                vstrt_args=tuple(VSTRT_ARGS.split()),
                tas_args=(
                    "--decode-method",
                    str(profile["decode_method"]),
                    "--writer",
                    str(profile["writer"]),
                ),
                tensor_dir=(directory / "tensor-quality").relative_to(root).as_posix(),
                product_dir=(directory / "product-output").relative_to(root).as_posix(),
                tensor_control=_verified_control("tensor-quality", profiles, sources, root),
                product_control=_verified_control("product-output", profiles, sources, root),
                quality_args=(
                    "--frames",
                    str(workload["clip"]["frames"]),
                    "--warmup-frames",
                    str(workload["benchmark"]["warmup_frames"]),
                    "--runs",
                    "1",
                    "--extra-runs",
                    "0",
                    "--idle-seconds",
                    "0",
                    "--keep-outputs",
                ),
            )
            for who, image in identity["images"].items():
                _require(
                    image["reference"] == operations.docker.IMAGES[who],
                    f"Unexpected benchmark image for {who}",
                )
            code = operations.run(root, "quality-gates", job)
            profile_result = _profile_result(
                directory,
                root=root,
                identity=identity,
                candidate_id=candidate_id,
                returncode=code,
                sources=sources,
            )
            _immutable_json(result_path, profile_result)
        else:
            print("  SKIP verified quality evidence", flush=True)
        profiles[candidate_id] = _load_profile(
            result_path, root=root, identity=identity, candidate_id=candidate_id, sources=sources
        )
        print(f"  {profiles[candidate_id]['status']}", flush=True)
    eligible = [key for key, value in profiles.items() if value["status"] == "valid"]
    report = {
        "schema_version": 2,
        "document_type": "tas-quality-preflight",
        "status": "valid" if eligible else "invalid",
        "identity": identity,
        "profiles": profiles,
        "eligible_candidates": eligible,
    }
    _immutable_json(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--variant", choices=["720p", "1080p"], required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--tas-engine", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main() -> None:
    try:
        report = run_preflight(PreflightOptions(**vars(build_parser().parse_args())))
    except (
        RuntimeError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"ERROR: TAS preflight infrastructure/evidence failure: {exc}", file=sys.stderr)
        sys.exit(2)
    print(
        f"TAS quality preflight {report['status']}: "
        f"{len(report['eligible_candidates'])}/4 eligible",
        flush=True,
    )
    if not report["eligible_candidates"]:
        print("ERROR: No eligible TAS I/O configuration", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
