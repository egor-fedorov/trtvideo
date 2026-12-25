#!/usr/bin/env python3
"""Plan or run the TensorRT 11 trtexec inference-ceiling benchmark."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.scripts.contracts.benchmark import (
    CompetitorError,
    asset_requirement,
    benchmark_parameters,
    implementation_config,
    load_json,
    plan_document,
)
from benchmarks.scripts.contracts.engine import (
    EngineContractError,
    load_engine_contract,
    locked_onnx_sha256,
    validate_static_engine_contract,
)
from benchmarks.scripts.contracts.numbers import is_finite_number, is_integer
from benchmarks.scripts.runtime.cpu import snapshot_child_cpu, summarize_child_cpu
from benchmarks.scripts.runtime.environment import (
    collect_environment,
    environment_errors,
    relative_artifact_path,
    write_json,
)
from benchmarks.scripts.runtime.io import write_json_target, write_summary_target
from benchmarks.scripts.runtime.nvml import NvmlSampler, summarize_samples, write_samples
from benchmarks.scripts.runtime.process import ProcessResult, run_logged
from benchmarks.scripts.runtime.suite import (
    SuitePolicy,
    SuiteRunner,
    canonical_suite_errors,
    report_publishability_errors,
    suite_publishability_errors,
)
from benchmarks.scripts.runtime.video_suite import asset_record
from benchmarks.scripts.workloads.manifest import WorkloadError, find_model_variant
from trtvideo.artifacts import locked_directory

NUMBER = r"([0-9]+(?:\.[0-9]+)?)"


def build_trtexec_command(
    args: argparse.Namespace,
    *,
    export_times: Path,
    iterations: int,
) -> list[str]:
    """Build an exact-iteration TensorRT 11 trtexec command."""
    command = [
        "trtexec",
        f"--loadEngine={args.engine}",
        f"--device={args.gpu_id}",
        f"--warmUp={args.warmup_ms}",
        "--duration=0",
        f"--iterations={iterations}",
        "--avgRuns=1",
        "--percentile=50,95,99",
        f"--exportTimes={export_times}",
    ]
    if not args.cuda_graph:
        command.append("--noCudaGraph")
    return command


def parse_trtexec_output(output: str) -> dict[str, float]:
    """Parse stable TensorRT summary fields without depending on table layout."""
    patterns = {
        "throughput_qps": rf"Throughput:\s*{NUMBER}\s*qps",
        "latency_median_ms": rf"Latency:.*?median\s*=\s*{NUMBER}\s*ms",
        "latency_p95_ms": rf"Latency:.*?percentile\(95%\)\s*=\s*{NUMBER}\s*ms",
        "gpu_compute_median_ms": rf"GPU Compute Time:.*?median\s*=\s*{NUMBER}\s*ms",
        "gpu_compute_p95_ms": (rf"GPU Compute Time:.*?percentile\(95%\)\s*=\s*{NUMBER}\s*ms"),
    }
    metrics: dict[str, float] = {}
    for name, pattern in patterns.items():
        match = re.search(pattern, output, flags=re.DOTALL)
        if match is None:
            raise CompetitorError(f"trtexec output has no {name}")
        metrics[name] = float(match.group(1))
    # "Iterations:" echoes the request. Only the timing trace counts measured queries.
    traces = re.findall(
        rf"\bTiming trace has\s+([0-9]+)\s+quer(?:y|ies)\b(?:\s+over\s+{NUMBER}\s+s\b)?",
        output,
    )
    if len(traces) > 1:
        raise CompetitorError("trtexec output has multiple timing traces")
    if traces:
        count, duration = traces[0]
        metrics["timing_trace_queries"] = int(count)
        if duration:
            metrics["timing_trace_sec"] = float(duration)
    return metrics


def verify_trtexec_timing(
    metrics: dict[str, Any],
    parameters: dict[str, Any],
    wall_time: object,
    *,
    times: Path,
    output: str | None = None,
) -> None:
    """Check measured queries and elapsed times without inventing legacy observations."""
    frames, warmup = parameters["frames"], parameters.get("warmup_ms")
    qps = metrics.get("throughput_qps")
    if not is_finite_number(qps) or qps <= 0:
        raise CompetitorError("Invalid trtexec throughput")
    if not is_integer(warmup) or warmup < 0 or not is_finite_number(wall_time) or wall_time <= 0:
        raise CompetitorError("Invalid trtexec process or warmup time")
    observed = parse_trtexec_output(output) if output is not None else {}
    if observed and observed["throughput_qps"] != qps:
        raise CompetitorError("trtexec throughput differs from the saved log")
    # Old processed_iterations was copied from the command, not observed.
    if "processed_iterations" in metrics and (
        not is_integer(metrics["processed_iterations"]) or metrics["processed_iterations"] != frames
    ):
        raise CompetitorError("Inconsistent trtexec processed_iterations")
    measured = False
    for record in (metrics, observed):
        if "timing_trace_queries" in record:
            count = record["timing_trace_queries"]
            if not is_integer(count) or count != frames:
                raise CompetitorError(
                    "trtexec timing trace count (timing_trace_queries) differs from request"
                )
            measured = True
    if times.exists():
        entries = json.loads(times.read_bytes())
        if not isinstance(entries, list) or len(entries) != frames:
            raise CompetitorError("trtexec exported timing count differs from request")
        measured = True
    # trtexec prints throughput and elapsed seconds independently to six significant digits.
    seconds = frames / qps if measured else 0.0
    if not math.isfinite(seconds):
        raise CompetitorError("Invalid trtexec measurement duration")
    tolerance = max(0.001, seconds * 1e-5)
    for record in (metrics, observed):
        if "timing_trace_sec" in record:
            reported = record["timing_trace_sec"]
            if (
                not measured
                or not is_finite_number(reported)
                or reported <= 0
                or not math.isclose(reported, seconds, rel_tol=0.0, abs_tol=tolerance)
            ):
                raise CompetitorError("trtexec timing trace duration differs from throughput")
    if wall_time + tolerance < warmup / 1000 + seconds:
        raise CompetitorError("trtexec process time is shorter than warmup and measurement")


def _implementation_environment(
    implementation: dict[str, Any],
    gpu: dict[str, Any],
) -> dict[str, Any]:
    environment = collect_environment(gpu)
    environment["image"] = {
        "reference": os.environ.get("TRTVIDEO_IMAGE_REF", implementation["image"]),
        "id": os.environ.get("TRTVIDEO_IMAGE_ID", "unknown"),
        "base_reference": os.environ.get("TRTVIDEO_BASE_IMAGE", implementation["source"]),
        "repository_revision": os.environ.get("TRTVIDEO_BUILD_REVISION", "unknown"),
        "source_dirty": os.environ.get("TRTVIDEO_BUILD_DIRTY", "unknown"),
    }
    environment["implementation"] = implementation
    return environment


def _run_trtexec(
    command: list[str],
    *,
    stdout_path: Path,
    stderr_path: Path,
) -> ProcessResult:
    return run_logged([command], stdout_path, stderr_path, label="trtexec")


def build_plan(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a machine-readable trtexec plan and return the workload manifest."""
    manifest = load_json(Path(args.manifest))
    implementations = load_json(Path(args.implementations))
    implementation = implementation_config(implementations, "trtexec")
    args.warmup_frames = manifest["benchmark"]["warmup_frames"]
    parameters = benchmark_parameters(args, manifest)
    parameters.pop("warmup_frames")
    parameters.update(
        {
            "gpu_id": args.gpu_id,
            "warmup_ms": args.warmup_ms,
            "cuda_graph": args.cuda_graph,
            "data_transfers": False,
        }
    )
    command = build_trtexec_command(
        args,
        export_times=Path(args.output_dir) / "run-NN" / "trtexec.times.json",
        iterations=parameters["frames"],
    )
    plan = plan_document(
        product="trtexec",
        backend="TensorRT",
        implementation=implementation,
        manifest=manifest,
        variant_name=args.variant,
        parameters=parameters,
        commands={"measured": [command]},
        assets=[
            asset_requirement(args.engine, "engine"),
            asset_requirement(args.onnx, "onnx"),
            asset_requirement(manifest["lock_path"], "asset_lock"),
            asset_requirement(args.manifest, "workload_manifest"),
        ],
        limitations=[
            "trtexec excludes video decode, colorspace conversion, encode and mux.",
            "NVML process samples include engine setup and millisecond-based warmup; "
            "throughput comes from trtexec's measured iterations.",
        ],
    )
    return plan, manifest


@dataclass(frozen=True)
class TrtexecRunContext:
    """Immutable dependencies required to execute one diagnostic run."""

    args: argparse.Namespace
    plan: dict[str, Any]
    workload: dict[str, Any]
    parameters: dict[str, Any]
    output_dir: Path
    sampler: NvmlSampler
    environment: dict[str, Any]
    assets: dict[str, Any]
    root: Path


def _run_one(context: TrtexecRunContext, run_index: int) -> dict[str, Any]:
    parameters = context.parameters
    run_dir = context.output_dir / f"run-{run_index:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = run_dir / "trtexec.stdout.log"
    stderr_path = run_dir / "trtexec.stderr.log"
    times_path = run_dir / "trtexec.times.json"
    samples_path = run_dir / "nvml.samples.jsonl"
    manifest_path = run_dir / "manifest.json"
    command = build_trtexec_command(
        context.args,
        export_times=times_path,
        iterations=parameters["frames"],
    )
    cpu_before = snapshot_child_cpu()
    context.sampler.start(time.perf_counter())
    try:
        result = _run_trtexec(
            command,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
    finally:
        cpu_after = snapshot_child_cpu()
        raw_samples = context.sampler.stop()
    returncode = result.returncode
    wall_time = (result.process_finished_ns - result.process_started_ns) / 1e9
    samples = context.sampler.samples_relative_to(raw_samples, result.process_started_ns / 1e9)
    cpu_summary = summarize_child_cpu(
        cpu_before,
        cpu_after,
        wall_time_sec=wall_time,
    ).as_dict()
    write_samples(samples_path, samples)
    combined_output = "\n".join(
        (
            stdout_path.read_text(encoding="utf-8", errors="replace"),
            stderr_path.read_text(encoding="utf-8", errors="replace"),
        )
    )
    errors = []
    parsed: dict[str, float] = {}
    if returncode != 0:
        errors.append(f"trtexec exited with code {returncode}")
        if result.timeout_seconds is not None:
            errors.append(f"trtexec timed out after {result.timeout_seconds}s")
    else:
        try:
            parsed = parse_trtexec_output(combined_output)
            verify_trtexec_timing(parsed, parameters, wall_time, times=times_path)
        except (CompetitorError, OSError, ValueError) as exc:
            errors.append(str(exc))
    nvml = summarize_samples(
        samples,
        wall_time_sec=wall_time,
        frames=parameters["frames"],
        sample_interval_ms=parameters["nvml_sample_interval_ms"],
        max_compute_processes=1,
        max_graphics_processes=0,
    )
    if not nvml.get("valid"):
        errors.extend(nvml.get("errors", []))
    reproducibility_errors = environment_errors(context.environment)
    errors.extend(reproducibility_errors)
    run_manifest = {
        "schema_version": 1,
        "status": "valid" if not errors else "invalid",
        "run_index": run_index,
        "product": "trtexec",
        "backend": "TensorRT",
        "workload_id": context.workload["id"],
        "benchmark_contract_version": context.workload["benchmark"]["contract_version"],
        "variant": context.args.variant,
        "implementation": context.plan["implementation"],
        "parameters": parameters,
        "command": command,
        "assets": context.assets,
        "environment": context.environment,
        "metrics": {
            **parsed,
            "process_wall_time_sec": wall_time,
            "cpu": cpu_summary,
            "nvml": nvml,
            "nvml_scope": "process-including-setup-and-warmup",
        },
        "reproducibility": {
            "publishable": not reproducibility_errors,
            "errors": reproducibility_errors,
        },
        "artifacts": {
            "manifest": relative_artifact_path(manifest_path, context.root),
            "stdout": relative_artifact_path(stdout_path, context.root),
            "stderr": relative_artifact_path(stderr_path, context.root),
            "times": relative_artifact_path(times_path, context.root),
            "nvml_samples": relative_artifact_path(samples_path, context.root),
        },
        "errors": errors,
    }
    write_json(manifest_path, run_manifest)
    return run_manifest


def _throughput_qps(manifest: dict[str, Any]) -> float:
    value = manifest.get("metrics", {}).get("throughput_qps")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise CompetitorError("Valid trtexec run has no throughput_qps metric")
    return float(value)


def _power_limit(manifest: dict[str, Any]) -> float | None:
    value = manifest.get("metrics", {}).get("nvml", {}).get("power", {}).get("limit_w")
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise CompetitorError("trtexec run has an invalid GPU power limit")
    return float(value)


def _verified_assets(args: argparse.Namespace, manifest: dict[str, Any]) -> dict[str, Any]:
    root = Path.cwd()
    engine = Path(args.engine)
    if not engine.resolve().is_relative_to(root):
        raise EngineContractError("trtexec engine must be inside the checkout")
    onnx = Path(args.onnx)
    expected = find_model_variant(manifest, args.variant)["fp16_path"]
    if onnx.resolve() != (root / expected).resolve():
        raise EngineContractError("Expected the canonical ONNX path for this workload")
    sidecar, _ = load_engine_contract(engine)
    validate_static_engine_contract(sidecar, manifest, args.variant, onnx)
    lock = load_json(root / manifest["lock_path"])
    if locked_onnx_sha256(lock, manifest, args.variant) != sidecar["model_sha256"]:
        raise EngineContractError("Engine ONNX SHA256 differs from the canonical asset lock")

    # Retain small, independently verifiable records, not the engine or weights.
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    # Claim the empty attempt with its first two records before starting NVML.
    with locked_directory(output, wait=False):
        if any(output.iterdir()):
            raise CompetitorError(
                f"trtexec output directory is not empty: {output}. "
                "Choose a new directory or resume the diagnostics workflow."
            )
        write_json(output / "engine.json", sidecar)
        write_json(output / "assets.json", lock)
    return {
        "workload_manifest": asset_record("workload_manifest", Path(args.manifest), root),
        "engine_manifest": asset_record("engine_manifest", output / "engine.json", root),
        "asset_lock": asset_record("asset_lock", output / "assets.json", root),
        "engine": {
            "path": relative_artifact_path(engine, root),
            "sha256": sidecar["engine_sha256"],
            "size_bytes": engine.stat().st_size,
        },
        "onnx": {
            "path": expected,
            "sha256": sidecar["model_sha256"],
            "size_bytes": onnx.stat().st_size,
        },
    }


def _run_suite(
    args: argparse.Namespace,
    plan: dict[str, Any],
    manifest: dict[str, Any],
) -> tuple[dict[str, Any], int]:
    parameters = plan["parameters"]
    output_dir = Path(args.output_dir)
    assets = _verified_assets(args, manifest)
    sampler = NvmlSampler(args.gpu_id, parameters["nvml_sample_interval_ms"])
    gpu = sampler.initialize()
    environment = _implementation_environment(plan["implementation"], gpu)
    root = Path.cwd()
    context = TrtexecRunContext(
        # Replay must work without the original symlink or even the models directory.
        args=argparse.Namespace(**(vars(args) | {"engine": assets["engine"]["path"]})),
        plan=plan,
        workload=manifest,
        parameters=parameters,
        output_dir=output_dir,
        sampler=sampler,
        environment=environment,
        assets=assets,
        root=root,
    )
    suite_runner = SuiteRunner(
        SuitePolicy.from_parameters(parameters),
        label="trtexec",
        frames=parameters["frames"],
        metric_reader=_throughput_qps,
        power_limit_reader=_power_limit,
    )
    try:
        suite_result = suite_runner.execute(lambda index: _run_one(context, index))
    finally:
        sampler.shutdown()

    runs = list(suite_result.runs)
    statistics = suite_result.statistics
    spread = statistics["relative_spread"]
    status = suite_result.status
    canonical_errors = canonical_suite_errors(
        parameters,
        manifest["benchmark"],
        include_warmup_frames=False,
    )
    publishability_errors = suite_publishability_errors(
        status=status,
        canonical_errors=canonical_errors,
        runs=runs,
    )
    summary = {
        "schema_version": 1,
        "document_type": "benchmark-result",
        "status": status,
        "publishable": not publishability_errors,
        "publishability": {
            "canonical_contract": not canonical_errors,
            "errors": publishability_errors,
        },
        "product": "trtexec",
        "backend": "TensorRT",
        "workload_id": manifest["id"],
        "benchmark_contract_version": manifest["benchmark"]["contract_version"],
        "variant": args.variant,
        "implementation": plan["implementation"],
        "parameters": parameters,
        "statistics": statistics,
        "errors": list(suite_result.errors),
        "runs": [
            {
                "index": run["run_index"],
                "status": run["status"],
                "manifest": run["artifacts"]["manifest"],
                "throughput_qps": run["metrics"].get("throughput_qps"),
            }
            for run in runs
        ],
    }
    write_json(output_dir / "suite.json", summary)
    print(
        f"Benchmark suite {status}: median={statistics['median_fps']!r} qps, spread={spread!r}",
        file=sys.stderr,
    )
    report_publishability_errors(
        publishability_errors,
        acceptance_only=False,
    )
    return summary, 0 if status == "valid" else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark a TensorRT engine with trtexec")
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--implementations",
        default="/app/benchmarks/implementations.json",
    )
    parser.add_argument("--variant", choices=["720p", "1080p"], default="1080p")
    parser.add_argument("--engine", required=True)
    parser.add_argument(
        "--onnx", required=True, help="Canonical FP16 ONNX for the selected workload"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--json", default=None, help="Plan/summary JSON path or '-'")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--frames", type=int, default=None, help="Requested iterations")
    parser.add_argument("--warmup-ms", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--extra-runs", type=int, default=None)
    parser.add_argument("--idle-seconds", type=float, default=None)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        if args.warmup_ms < 0:
            raise CompetitorError("--warmup-ms cannot be negative")
        plan, manifest = build_plan(args)
        if args.dry_run:
            write_json_target(plan, args.json)
            return
        summary, returncode = _run_suite(args, plan, manifest)
        write_summary_target(args.json, summary)
    except (
        CompetitorError,
        EngineContractError,
        OSError,
        ValueError,
        WorkloadError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(returncode)


if __name__ == "__main__":
    main()
