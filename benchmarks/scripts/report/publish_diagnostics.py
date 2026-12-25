"""Build a compact diagnostic publication from raw trtexec and Nsight evidence."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path, PurePosixPath
from typing import Any

from benchmarks.scripts.contracts.benchmark import CompetitorError
from benchmarks.scripts.contracts.engine import (
    EngineContractError,
    locked_onnx_sha256,
    validate_static_engine_metadata,
)
from benchmarks.scripts.contracts.numbers import is_finite_number, is_integer
from benchmarks.scripts.diagnostics.nsight_evidence import (
    require_standalone_sqlite,
    verify_nsight_evidence,
)
from benchmarks.scripts.runners.trtexec import build_trtexec_command, verify_trtexec_timing
from benchmarks.scripts.runtime.io import read_json_snapshot, read_verified_json, sha256_file
from benchmarks.scripts.runtime.nvml import sensor_error, valid_measured_sampling
from benchmarks.scripts.runtime.suite import (
    canonical_suite_errors,
    compute_suite_statistics,
    should_extend_suite,
)
from benchmarks.scripts.workloads.manifest import WorkloadError, find_model_variant
from trtvideo.artifacts import write_atomic_text

CANONICAL_ROOT = PurePosixPath("artefacts/benchmarks/diagnostics")
DEFAULT_OUTPUT = Path("benchmarks/results/rtx-3090/diagnostics.json")
TRTEXEC_WORKLOADS = (
    ("realesrgan_x2plus_madrid", "RealESRGAN_x2plus", "realesrgan-x2plus-madrid-v1", "720p"),
    ("realesrgan_x2plus_madrid", "RealESRGAN_x2plus", "realesrgan-x2plus-madrid-v1", "1080p"),
    ("liveaction_span_madrid", "SPAN", "liveaction-span-madrid-v1", "720p"),
    ("liveaction_span_madrid", "SPAN", "liveaction-span-madrid-v1", "1080p"),
)
NSIGHT_WORKLOAD = ("liveaction_span_madrid", "liveaction-span-madrid-v1", "1080p")
REQUIRED_SQLITE_TABLES = {
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUPTI_ACTIVITY_KIND_MEMCPY",
    "ENUM_CUDA_MEMCPY_OPER",
    "ENUM_VIDEO_ENGINE_TYPE",
    "GPU_VIDEO_ENGINE_WORKLOAD",
    "NVTX_EVENTS",
    "StringIds",
}

Interval = tuple[int, int]


class DiagnosticPublicationError(RuntimeError):
    """Diagnostic evidence is incomplete, inconsistent, or invalid."""


def _digest(path: Path) -> str:
    try:
        return sha256_file(path)
    except OSError as exc:
        raise DiagnosticPublicationError(f"Cannot hash {path}: {exc}") from exc


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DiagnosticPublicationError(message)


def _source_is_clean(environment: dict[str, Any]) -> bool:
    image = environment.get("image")
    return isinstance(image, dict) and image.get("source_dirty") in (False, "0")


class EvidenceSource:
    """Resolve copied diagnostics while retaining canonical artifact paths."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def _contained(self, path: Path) -> Path:
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError) as exc:
            raise DiagnosticPublicationError(f"Cannot resolve diagnostic artifact: {path}") from exc
        _require(resolved.is_relative_to(self.root), f"Evidence escapes diagnostics root: {path}")
        return resolved

    def canonical(self, path: Path) -> str:
        return (CANONICAL_ROOT / self._contained(path).relative_to(self.root)).as_posix()

    def resolve(self, path: str | PurePosixPath) -> Path:
        try:
            relative = PurePosixPath(path).relative_to(CANONICAL_ROOT)
        except ValueError as exc:
            raise DiagnosticPublicationError(f"Artifact path escapes diagnostics: {path}") from exc
        _require(
            bool(relative.parts) and ".." not in relative.parts, f"Invalid artifact path: {path}"
        )
        return self._contained(self.root / relative)


def _merge_intervals(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _interval_duration(intervals: list[Interval]) -> int:
    return sum(end - start for start, end in _merge_intervals(intervals))


def _overlap_duration(left: list[Interval], right: list[Interval]) -> int:
    left_merged = _merge_intervals(left)
    right_merged = _merge_intervals(right)
    left_index = 0
    right_index = 0
    total = 0
    while left_index < len(left_merged) and right_index < len(right_merged):
        left_start, left_end = left_merged[left_index]
        right_start, right_end = right_merged[right_index]
        total += max(0, min(left_end, right_end) - max(left_start, right_start))
        if left_end < right_end:
            left_index += 1
        else:
            right_index += 1
    return total


def _clipped_intervals(
    connection: sqlite3.Connection,
    table: str,
    start: int,
    end: int,
    *,
    clause: str = "",
    parameters: tuple[Any, ...] = (),
) -> list[Interval]:
    query = f"SELECT MAX(start, ?), MIN(end, ?) FROM {table} WHERE end > ? AND start < ?"
    if clause:
        query += f" AND {clause}"
    rows = connection.execute(query, (start, end, start, end, *parameters))
    return [(int(row[0]), int(row[1])) for row in rows if row[1] > row[0]]


def _enum_id(connection: sqlite3.Connection, table: str, name: str) -> int:
    rows = connection.execute(f"SELECT id FROM {table} WHERE name = ?", (name,)).fetchall()
    if len(rows) != 1:
        raise DiagnosticPublicationError(f"Nsight SQLite lacks one {table}.{name} value")
    return int(rows[0][0])


def _frame_loop(connection: sqlite3.Connection) -> Interval:
    rows = connection.execute(
        """
        SELECT event.start, event.end
        FROM NVTX_EVENTS AS event
        LEFT JOIN StringIds AS string ON string.id = event.textId
        WHERE COALESCE(string.value, event.text) = 'trtvideo.frame_loop'
        """
    ).fetchall()
    if len(rows) != 1 or rows[0][1] is None or rows[0][1] <= rows[0][0]:
        raise DiagnosticPublicationError("Nsight SQLite lacks one complete trtvideo.frame_loop")
    return int(rows[0][0]), int(rows[0][1])


def _copy_rows(
    connection: sqlite3.Connection,
    copy_kind: int,
    start: int,
    end: int,
) -> list[tuple[int, int, int]]:
    rows = connection.execute(
        """
        SELECT MAX(start, ?), MIN(end, ?), bytes
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE copyKind = ? AND end > ? AND start < ?
        """,
        (start, end, copy_kind, start, end),
    )
    return [(int(row[0]), int(row[1]), int(row[2])) for row in rows if row[1] > row[0]]


def analyze_nsight_sqlite(path: Path, *, frames: int) -> dict[str, Any]:
    """Derive frame-loop overlap and copy findings from an Nsight SQLite export."""
    _require(is_integer(frames) and frames > 0, "Nsight frame count must be a positive integer")
    path = path.resolve()
    require_standalone_sqlite(path, error=DiagnosticPublicationError)
    try:
        connection = sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)
    except sqlite3.Error as exc:
        raise DiagnosticPublicationError(f"Cannot open Nsight SQLite {path}: {exc}") from exc
    try:
        tables = {
            str(row[0])
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        missing = sorted(REQUIRED_SQLITE_TABLES - tables)
        _require(not missing, f"Nsight SQLite lacks tables: {', '.join(missing)}")

        frame_start, frame_end = _frame_loop(connection)
        frame_duration = frame_end - frame_start
        kernels = _clipped_intervals(
            connection,
            "CUPTI_ACTIVITY_KIND_KERNEL",
            frame_start,
            frame_end,
        )
        _require(bool(kernels), "Nsight frame loop contains no CUDA kernels")
        kernel_duration = _interval_duration(kernels)

        video_overlap: dict[str, float] = {}
        for label, enum_name in (("nvdec", "NVDEC"), ("nvenc", "NVENC")):
            engine_id = _enum_id(connection, "ENUM_VIDEO_ENGINE_TYPE", enum_name)
            intervals = _clipped_intervals(
                connection,
                "GPU_VIDEO_ENGINE_WORKLOAD",
                frame_start,
                frame_end,
                clause="engineType = ?",
                parameters=(engine_id,),
            )
            duration = _interval_duration(intervals)
            _require(duration > 0, f"Nsight frame loop contains no {enum_name} workload")
            video_overlap[label] = _overlap_duration(intervals, kernels) / duration * 100.0

        copy_kinds = {
            label: _enum_id(connection, "ENUM_CUDA_MEMCPY_OPER", enum_name)
            for label, enum_name in (
                ("h2d", "CUDA_MEMCPY_KIND_HTOD"),
                ("d2h", "CUDA_MEMCPY_KIND_DTOH"),
                ("d2d", "CUDA_MEMCPY_KIND_DTOD"),
            )
        }
        copies = {
            label: _copy_rows(connection, kind, frame_start, frame_end)
            for label, kind in copy_kinds.items()
        }
        startup_h2d = connection.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(bytes), 0)
            FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind = ? AND end <= ?
            """,
            (copy_kinds["h2d"], frame_start),
        ).fetchone()
        _require(startup_h2d is not None, "Cannot summarize startup H2D copies")

        h2d_bytes = sum(row[2] for row in copies["h2d"])
        d2h_bytes = sum(row[2] for row in copies["d2h"])
        d2d_bytes = sum(row[2] for row in copies["d2d"])
        d2d_duration = sum(row[1] - row[0] for row in copies["d2d"])
        return {
            "frame_loop_sec": frame_duration / 1_000_000_000.0,
            "cuda_kernel_time_coverage_of_frame_loop_percent": (
                kernel_duration / frame_duration * 100.0
            ),
            "nvdec_overlap_with_cuda_kernels_percent": video_overlap["nvdec"],
            "nvenc_overlap_with_cuda_kernels_percent": video_overlap["nvenc"],
            "startup_h2d_copy_count": int(startup_h2d[0]),
            "startup_h2d_mib": int(startup_h2d[1]) / 1024.0**2,
            "frame_loop_h2d_copy_count": len(copies["h2d"]),
            "frame_loop_h2d_mib": h2d_bytes / 1024.0**2,
            "frame_loop_d2h_copy_count": len(copies["d2h"]),
            "frame_loop_d2h_mib": d2h_bytes / 1024.0**2,
            "frame_loop_d2d_copy_count": len(copies["d2d"]),
            "per_frame_d2d_mib": d2d_bytes / frames / 1024.0**2,
            "per_frame_d2d_time_ms": d2d_duration / frames / 1_000_000.0,
            "material_per_frame_h2d_or_d2h": bool(h2d_bytes or d2h_bytes),
        }
    except sqlite3.Error as exc:
        raise DiagnosticPublicationError(f"Cannot analyze Nsight SQLite {path}: {exc}") from exc
    finally:
        connection.close()


def _environment_contract(environment: dict[str, Any]) -> dict[str, Any]:
    return {key: environment[key] for key in ("cpu", "gpu", "image")}


def _trtexec_path(value: str) -> str:
    """Compare full checkout paths without resolving unarchived model binaries."""
    path = PurePosixPath(value.removeprefix("/app/"))
    _require(
        bool(path.parts)
        and not path.is_absolute()
        and ".." not in path.parts
        and "\x00" not in value
        and not value.endswith(("/", "/.")),
        f"Invalid trtexec command path: {value!r}",
    )
    return str(path)


def _verify_trtexec_assets(
    directory: Path,
    source: EvidenceSource,
    base: str,
    variant: str,
    assets: dict[str, Any],
    contract_root: Path = Path("."),
) -> dict[str, Any]:
    def verified(key: str, path: Path, expected: str) -> dict[str, Any]:
        record = assets.get(key)
        if not isinstance(record, dict) or record.get("path") != expected:
            raise DiagnosticPublicationError(f"Wrong {key} path")
        return read_verified_json(
            path, sha256=record.get("sha256"), label=key, error=DiagnosticPublicationError
        )

    workload_path = f"benchmarks/workloads/{base}.json"
    manifest = verified("workload_manifest", contract_root / workload_path, workload_path)
    archive = PurePosixPath(source.canonical(directory))
    sidecar = verified(
        "engine_manifest", source.resolve(archive / "engine.json"), str(archive / "engine.json")
    )
    lock = verified(
        "asset_lock", source.resolve(archive / "assets.json"), str(archive / "assets.json")
    )
    try:
        onnx_sha = locked_onnx_sha256(lock, manifest, variant)
        validate_static_engine_metadata(sidecar, manifest, variant, onnx_sha)
        expected = find_model_variant(manifest, variant)["fp16_path"]
    except (EngineContractError, WorkloadError) as exc:
        raise DiagnosticPublicationError(f"Invalid trtexec engine: {exc}") from exc
    onnx = assets.get("onnx")
    _require(
        isinstance(onnx, dict) and onnx.get("path") == expected and onnx.get("sha256") == onnx_sha,
        "trtexec ONNX identity changed",
    )
    engine = assets.get("engine")
    _require(
        isinstance(engine, dict)
        and isinstance(engine.get("path"), str)
        and engine["path"] == _trtexec_path(engine["path"])
        and isinstance(engine.get("sha256"), str)
        and len(engine["sha256"]) == 64
        and engine["sha256"] == sidecar.get("engine_sha256"),
        "trtexec engine identity changed",
    )
    return manifest


def _trtexec_statistics(
    suite: dict[str, Any], workload: dict[str, Any], values: list[float]
) -> dict[str, Any]:
    parameters = suite["parameters"]
    benchmark = workload.get("benchmark")
    _require(
        workload.get("id") == suite["workload_id"]
        and isinstance(benchmark, dict)
        and benchmark.get("contract_version") == suite["benchmark_contract_version"],
        "Wrong trtexec workload contract",
    )
    errors = canonical_suite_errors(parameters, benchmark, include_warmup_frames=False)
    _require(not errors, f"Noncanonical trtexec parameters: {errors}")
    initial = parameters["initial_runs"]
    extra = parameters["extra_runs_on_spread"]
    _require(
        is_integer(initial) and initial > 0 and is_integer(extra) and extra >= 0,
        "Invalid trtexec run counts",
    )
    # Replay the extension decision on the initial runs, not the final distribution.
    expected = initial
    if should_extend_suite(values[:initial], parameters["spread_threshold"]):
        expected += extra
    _require(len(values) == expected, f"Expected {expected} trtexec runs, got {len(values)}")
    statistics = compute_suite_statistics(values)
    _require(
        statistics["relative_spread"] <= parameters["max_relative_spread"],
        "Unstable trtexec suite",
    )
    reported = suite.get("statistics")
    _require(
        reported == statistics
        and all(is_finite_number(v) for v in reported["values_fps"])
        and all(is_finite_number(v) for k, v in reported.items() if k != "values_fps"),
        "trtexec statistics differ from raw runs",
    )
    return statistics


def _verify_trtexec_command(
    manifest: dict[str, Any], run_dir: PurePosixPath, gpu: dict[str, Any]
) -> None:
    parameters = manifest["parameters"]
    # Older coordinator runs only recorded the host index. The exposed device was zero.
    device = parameters.get("gpu_id", 0)
    warmup = parameters.get("warmup_ms")
    _require(
        is_integer(device)
        and device >= 0
        and (device == 0 or device == gpu.get("index"))
        and is_integer(warmup)
        and warmup >= 0
        and is_integer(parameters["frames"])
        and parameters["cuda_graph"] is False
        and parameters["data_transfers"] is False,
        f"Invalid trtexec command parameters: {run_dir}",
    )
    times = run_dir / "trtexec.times.json"
    _require(
        manifest["artifacts"].get("times") == str(times),
        f"Wrong trtexec timing artifact: {run_dir}",
    )
    expected = build_trtexec_command(
        argparse.Namespace(
            engine=manifest["assets"]["engine"]["path"],
            gpu_id=device,
            warmup_ms=warmup,
            cuda_graph=parameters["cuda_graph"],
        ),
        export_times=Path(times),
        iterations=parameters["frames"],
    )
    command = manifest.get("command")
    if not isinstance(command, list) or not all(isinstance(arg, str) for arg in command):
        raise DiagnosticPublicationError(f"Invalid trtexec command: {run_dir}")
    options = []
    for arg in command[1:]:
        name, _, value = arg.partition("=")
        if name in ("--loadEngine", "--exportTimes"):
            arg = f"{name}={_trtexec_path(value)}"
        options.append(arg)
    # Preserve multiplicity so even identical duplicate options fail closed.
    _require(
        command[:1] == expected[:1] and sorted(options) == sorted(expected[1:]),
        f"Recorded trtexec command differs from contract: {run_dir}",
    )


def _trtexec_nvml(manifest: dict[str, Any], power_limit: float) -> dict[str, Any]:
    path = manifest["artifacts"]["manifest"]
    metrics = manifest["metrics"]
    nvml = metrics.get("nvml")
    if not isinstance(nvml, dict) or not valid_measured_sampling(
        nvml,
        manifest["parameters"].get("nvml_sample_interval_ms"),
        metrics.get("process_wall_time_sec"),
    ):
        raise DiagnosticPublicationError(f"Invalid trtexec NVML coverage: {path}")
    error = sensor_error(nvml, power_limit)
    if error:
        raise DiagnosticPublicationError(f"{error} for trtexec: {path}")
    return nvml


def _read_trtexec_run(
    source: EvidenceSource,
    directory: PurePosixPath,
    suite: dict[str, Any],
    index: int,
    run: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    expected = directory / f"run-{index:02d}" / "manifest.json"
    _require(
        isinstance(run, dict)
        and is_integer(run.get("index"))
        and run["index"] == index
        and run.get("status") == "valid"
        and run.get("manifest") == str(expected),
        f"Expected consecutive trtexec run {index}: {expected}",
    )
    path = source.resolve(expected)
    _require(source.canonical(path) == str(expected), f"Aliased trtexec manifest: {expected}")
    manifest, digest = read_json_snapshot(path, error=DiagnosticPublicationError)
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise DiagnosticPublicationError(f"Missing trtexec artifacts: {path}")
    _require(
        is_integer(manifest.get("run_index"))
        and manifest["run_index"] == index
        and artifacts.get("manifest") == str(expected),
        f"Wrong trtexec run identity: {path}",
    )
    for key in (
        "product",
        "backend",
        "implementation",
        "workload_id",
        "variant",
        "benchmark_contract_version",
        "parameters",
        "status",
        "errors",
    ):
        _require(manifest.get(key) == suite.get(key), f"trtexec run {key} drift: {path}")
    reproducibility = manifest.get("reproducibility")
    _require(
        isinstance(reproducibility, dict)
        and reproducibility.get("publishable") is True
        and reproducibility.get("errors") == [],
        f"Run is not reproducible: {path}",
    )
    metrics = manifest.get("metrics")
    if not isinstance(metrics, dict):
        raise DiagnosticPublicationError(f"Missing trtexec metrics: {path}")
    qps = metrics.get("throughput_qps")
    _require(
        is_finite_number(qps)
        and qps > 0
        and is_finite_number(run.get("throughput_qps"))
        and run["throughput_qps"] == qps,
        f"Invalid or inconsistent trtexec throughput: {path}",
    )

    def retained(key: str, filename: str) -> Path:
        canonical = expected.parent / filename
        raw = source.resolve(canonical)
        _require(
            source.canonical(raw) == str(canonical)
            and artifacts.get(key, str(canonical)) == str(canonical),
            f"Wrong trtexec {key} artifact: {path}",
        )
        return raw

    try:
        logs = []
        for key in ("stdout", "stderr"):
            raw = retained(key, f"trtexec.{key}.log")
            if raw.is_file():
                logs.append(raw.read_text(encoding="utf-8", errors="replace"))
        verify_trtexec_timing(
            metrics,
            suite["parameters"],
            metrics.get("process_wall_time_sec"),
            times=retained("times", "trtexec.times.json"),
            output="\n".join(logs).strip() or None,
        )
    except (CompetitorError, OSError, ValueError) as exc:
        raise DiagnosticPublicationError(f"{exc}: {path}") from exc
    return manifest, digest


def _compact_trtexec(
    source: EvidenceSource,
    base: str,
    workload_name: str,
    workload_id: str,
    variant: str,
    contract_root: Path = Path("."),
) -> tuple[dict[str, Any], dict[str, Any]]:
    directory = CANONICAL_ROOT / "trtexec" / f"{base}-{variant}"
    suite_path = source.resolve(directory / "suite.json")
    _require(source.canonical(suite_path) == str(directory / "suite.json"), "Aliased trtexec suite")
    suite, suite_sha = read_json_snapshot(suite_path, error=DiagnosticPublicationError)
    _require(suite.get("document_type") == "benchmark-result", f"Invalid suite: {suite_path}")
    _require(suite.get("product") == "trtexec", f"Unexpected product: {suite_path}")
    _require(suite.get("status") == "valid", f"Invalid trtexec suite: {suite_path}")
    _require(suite.get("publishable") is True, f"Unpublishable trtexec suite: {suite_path}")
    _require(suite.get("errors") == [], f"trtexec suite has errors: {suite_path}")
    _require(suite.get("workload_id") == workload_id, f"Wrong workload: {suite_path}")
    _require(suite.get("variant") == variant, f"Wrong variant: {suite_path}")
    _require(suite.get("benchmark_contract_version") == 2, f"Wrong contract: {suite_path}")
    parameters = suite.get("parameters")
    if not isinstance(parameters, dict):
        raise DiagnosticPublicationError(f"Invalid trtexec parameters: {suite_path}")
    _require(
        is_integer(parameters.get("frames")) and parameters["frames"] == 1000,
        f"Wrong trtexec frame count: {suite_path}",
    )
    _require(parameters.get("cuda_graph") is False, f"CUDA Graph enabled: {suite_path}")
    _require(parameters.get("data_transfers") is False, f"Transfers enabled: {suite_path}")

    runs = suite.get("runs")
    if not isinstance(runs, list) or not runs:
        raise DiagnosticPublicationError(f"trtexec suite has no runs: {suite_path}")
    snapshots = [
        _read_trtexec_run(source, directory, suite, index, run) for index, run in enumerate(runs, 1)
    ]
    manifests = [manifest for manifest, _ in snapshots]
    environment = manifests[0].get("environment")
    if not isinstance(environment, dict) or not _source_is_clean(environment):
        raise DiagnosticPublicationError(
            f"Missing environment or dirty trtexec source: {suite_path}"
        )
    assets = manifests[0].get("assets")
    if not isinstance(assets, dict):
        raise DiagnosticPublicationError("Missing trtexec model evidence")
    workload = _verify_trtexec_assets(
        suite_path.parent, source, base, variant, assets, contract_root
    )
    gpu = environment.get("gpu")
    if not isinstance(gpu, dict):
        raise DiagnosticPublicationError(f"Missing trtexec GPU environment: {suite_path}")
    if "index" in gpu:
        _require(
            is_integer(gpu["index"]) and gpu["index"] >= 0,
            f"Invalid trtexec host GPU index: {suite_path}",
        )
    power_limit = gpu.get("power_limit_w")
    if not is_finite_number(power_limit) or power_limit <= 0:
        raise DiagnosticPublicationError(f"Invalid trtexec GPU power limit: {suite_path}")
    for index, manifest in enumerate(manifests, 1):
        _require(manifest.get("environment") == environment, f"Run environment drift: {suite_path}")
        _require(manifest.get("assets") == assets, f"Run asset drift: {suite_path}")
        _verify_trtexec_command(manifest, directory / f"run-{index:02d}", gpu)
    values = [float(manifest["metrics"]["throughput_qps"]) for manifest in manifests]
    statistics = _trtexec_statistics(suite, workload, values)

    nvml = [_trtexec_nvml(manifest, power_limit) for manifest in manifests]
    result = {
        "workload_id": workload_id,
        "workload": workload_name,
        "variant": variant,
        "benchmark_contract_version": 2,
        "status": "valid",
        "publishable": True,
        "suite": {"path": source.canonical(suite_path), "sha256": suite_sha},
        "run_manifest_sha256": [digest for _, digest in snapshots],
        "assets": assets,
        "parameters": parameters,
        "statistics": statistics,
        "session_observations": {
            "peak_temperature_c": max(item["temperature"]["peak_c"] for item in nvml),
            "power_cap_observed": any(item["power"]["power_cap_observed"] for item in nvml),
            "throttle_reasons": sorted(
                {reason for item in nvml for reason in item["throttle_reasons"]}
            ),
        },
    }
    return result, environment


def _compact_nsight(
    source: EvidenceSource,
    expected_environment: dict[str, Any],
    revision: str,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    base, workload_id, variant = NSIGHT_WORKLOAD
    manifest_path = source.resolve(
        CANONICAL_ROOT / "nsight" / f"{base}-{variant}" / "manifest.json"
    )
    manifest, manifest_sha = read_json_snapshot(manifest_path, error=DiagnosticPublicationError)
    _require(manifest.get("workload_id") == workload_id, "Wrong Nsight workload")
    _require(manifest.get("variant") == variant, "Wrong Nsight variant")
    _require(manifest.get("benchmark_contract_version") == 2, "Wrong Nsight contract")
    try:
        frames, trace_path, sqlite_path = verify_nsight_evidence(
            manifest, directory=manifest_path.parent, resolve=source.resolve, digest=_digest
        )
    except (OSError, ValueError) as exc:
        raise DiagnosticPublicationError(str(exc)) from exc

    environment = manifest["environment"]
    _require(_source_is_clean(environment), "Nsight source is dirty")
    _require(environment["image"]["repository_revision"] == revision, "Nsight revision drift")
    _require(
        _environment_contract(environment) == _environment_contract(expected_environment),
        "Nsight hardware or image differs from trtexec",
    )
    for key, value in expected_environment["software"].items():
        _require(environment["software"].get(key) == value, f"Nsight software drift: {key}")

    findings = analyze_nsight_sqlite(sqlite_path, frames=frames)

    result = {
        "status": "valid",
        "publishable_as_performance_result": False,
        "workload_id": workload_id,
        "variant": variant,
        "benchmark_contract_version": 2,
        "frames": frames,
        "evidence": {
            "manifest": {
                "path": source.canonical(manifest_path),
                "sha256": manifest_sha,
            },
            "trace": {
                "path": source.canonical(trace_path),
                "sha256": manifest["artifacts"]["trace_sha256"],
                "size_bytes": trace_path.stat().st_size,
            },
            "sqlite": {
                "path": source.canonical(sqlite_path),
                "sha256": manifest["artifacts"]["sqlite_sha256"],
                "size_bytes": sqlite_path.stat().st_size,
            },
        },
        "output_validation": True,
        "findings": findings,
        "limitations": manifest["limitations"],
    }
    return result, str(manifest["started_at_utc"])[:10], environment


def build_document(source: EvidenceSource, contract_root: Path = Path(".")) -> dict[str, Any]:
    trtexec = []
    environments = []
    for base, workload_name, workload_id, variant in TRTEXEC_WORKLOADS:
        result, environment = _compact_trtexec(
            source,
            base,
            workload_name,
            workload_id,
            variant,
            contract_root,
        )
        trtexec.append(result)
        environments.append(environment)

    reference_environment = environments[0]
    for environment in environments[1:]:
        _require(environment == reference_environment, "trtexec environment drift across workloads")
    revision = str(reference_environment["image"]["repository_revision"])
    _require(len(revision) == 40, "Invalid diagnostic repository revision")
    nsight, date_utc, nsight_environment = _compact_nsight(
        source,
        reference_environment,
        revision,
    )

    return {
        "schema_version": 3,
        "document_type": "published_diagnostic_results",
        "status": "valid",
        "publishable": True,
        "scope": {
            "date_utc": date_utc,
            "measurement_revision": revision,
            "source_dirty": False,
            "claim_scope": (
                "TensorRT inference ceilings and one profiler trace; diagnostics are not "
                "product competitors or additional throughput campaigns."
            ),
        },
        "environment": {
            "cpu": nsight_environment["cpu"],
            "gpu": nsight_environment["gpu"],
            "image": nsight_environment["image"],
            "software": nsight_environment["software"],
        },
        "methodology": {
            "trtexec_scope": "Inference-only ceiling with CUDA Graph and transfers disabled",
            "engine_scope": (
                "The diagnostics workflow builds fresh equivalent-contract TensorRT engines. "
                "Their hashes identify this diagnostic class and are not assumed to match "
                "engines from a separate tuned workflow."
            ),
            "cross_class_pipeline_efficiency_derived": False,
        },
        "trtexec": trtexec,
        "nsight": nsight,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument(
        "--contract-root",
        type=Path,
        default=Path("."),
        help="Checkout containing the workload manifests used for the measurements",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    document = build_document(EvidenceSource(args.source_dir), args.contract_root)
    write_atomic_text(args.output, json.dumps(document, indent=2, allow_nan=False) + "\n")
    print(f"Published diagnostic results: {args.output}")


if __name__ == "__main__":
    main()
