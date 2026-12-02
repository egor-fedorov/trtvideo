#!/usr/bin/env python3
"""Execute the canonical trtvideo benchmark workload."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from benchmarks.scripts.runners.benchmark_trtvideo import execute_suite
from benchmarks.scripts.runners.trtvideo_suite import BenchmarkConfig
from benchmarks.scripts.workloads.manifest import (
    WorkloadError,
    find_clip_variant,
    load_manifest,
)


def workload_config(args: argparse.Namespace, manifest: dict[str, Any]) -> BenchmarkConfig:
    benchmark = manifest["benchmark"]
    variant = find_clip_variant(manifest, args.variant)

    def setting(key: str, option: str) -> Any:
        value = getattr(args, option)
        return benchmark[key] if value is None else value

    return BenchmarkConfig(
        engine=Path(args.engine),
        input_path=Path(variant["path"]),
        output_dir=Path(args.output_dir),
        workload_manifest=Path(args.manifest),
        variant=args.variant,
        gpu_id=args.gpu_id,
        bitrate_mbps=float(variant["benchmark_output"]["bitrate_mbps"]),
        warmup_frames=setting("warmup_frames", "warmup_frames"),
        frames=setting("measured_frames", "frames"),
        initial_runs=setting("initial_runs", "runs"),
        extra_runs=setting("extra_runs_on_spread", "extra_runs"),
        spread_threshold=benchmark["spread_threshold"],
        idle_seconds=setting("idle_seconds", "idle_seconds"),
        sample_interval_ms=benchmark["nvml_sample_interval_ms"],
        keep_outputs=args.keep_outputs,
        validate_bitrate=not args.skip_bitrate_validation,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the canonical trtvideo benchmark")
    parser.add_argument("--manifest", required=True, help="Canonical workload manifest")
    parser.add_argument("--variant", choices=["720p", "1080p"], default="1080p")
    parser.add_argument("--engine", required=True, help="Engine built for the selected variant")
    parser.add_argument("--output-dir", required=True, help="Git-ignored raw artifact directory")
    parser.add_argument("--json", default=None, help="Optional summary JSON path or '-'")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--warmup-frames", type=int, default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--extra-runs", type=int, default=None)
    parser.add_argument("--idle-seconds", type=float, default=None)
    parser.add_argument("--keep-outputs", action="store_true")
    parser.add_argument("--skip-bitrate-validation", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        manifest = load_manifest(Path(args.manifest))
        code = execute_suite(workload_config(args, manifest), args.json)
    except (OSError, ValueError, WorkloadError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(code)


if __name__ == "__main__":
    main()
