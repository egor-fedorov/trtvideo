"""GPU-resident TensorRT video processing CLI."""

import argparse
import ctypes
import os
import signal
import sys
import threading
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Never, TextIO, cast

from trtvideo import package_version
from trtvideo.pipelines.config import PipelineError, ProcessConfig, default_output_path


def build_parser() -> argparse.ArgumentParser:
    """Create the NVDEC/CV-CUDA/TensorRT/NVENC processing parser."""
    production = os.environ.get("TRTVIDEO_IMAGE_VARIANT") == "production"
    check = "compatibility-check (static ONNX only)" if production else "compatibility-check"
    epilog = (
        "Subcommands (trtvideo COMMAND --help):\n"
        "  Diagnostics: doctor\n"
        f"  Compatibility: {check}, compatibility-report\n"
        "  Input preparation: prepare-compatibility-input\n"
        "  Engine compilation: build-engine"
    )
    if not production:
        epilog += "\n  Model tools: demo, export-onnx, prepare-onnx"
    parser = argparse.ArgumentParser(
        prog="trtvideo",
        description="GPU-resident TensorRT video processing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {package_version()}")
    parser.add_argument("--engine", required=True, help="Path to .engine file")
    parser.add_argument(
        "--engine-manifest", type=Path, help="Custom model domain sidecar (default: ENGINE.json)"
    )
    parser.add_argument(
        "--hdr-mode",
        choices=["preserve", "tonemap"],
        help="Preserve PQ/HLG for an HDR model, or map to 100-nit BT.709 before an SDR model",
    )
    parser.add_argument("--input", required=True, help="Input video")
    parser.add_argument("--output", default=None, help="Output video")
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA GPU index")
    parser.add_argument(
        "--cuda-wait",
        choices=("auto", "blocking"),
        default="auto",
        help="Keep CUDA scheduling unchanged (auto) or sleep during GPU waits to reduce "
        "CPU use at a possible throughput cost (blocking)",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Limit frames (0 = all)")
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=1,
        help="Initial frames excluded from profile and frame-body summaries",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Emit human and JSONL progress every N frames",
    )
    parser.add_argument(
        "--result-json",
        default=None,
        help="Write a versioned completion document to PATH, or '-' for stdout",
    )
    parser.add_argument(
        "--progress-jsonl",
        default=None,
        help="Write interval progress events as JSON Lines to PATH, or '-' for stdout",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help=(
            "Print isolated stage timings; serializes the pipeline per frame, "
            "so timings are not additive and FPS is not throughput"
        ),
    )
    parser.add_argument(
        "--profile-json",
        default=None,
        help=(
            "Write isolated stage timings as JSON; serializes the pipeline per "
            "frame and is not a throughput measurement"
        ),
    )
    parser.add_argument(
        "--benchmark-lifecycle-json",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--bitrate-mbps",
        type=float,
        default=None,
        help=(
            "Explicit NVENC target bitrate in Mbps; the default estimates it from source bitrate"
        ),
    )
    parser.add_argument(
        "--codec",
        choices=["h264", "hevc"],
        help="NVENC codec (default: HEVC for HDR preservation, H.264 otherwise)",
    )
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("--verbose", action="store_true", help="Verbose output")
    verbosity.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress human status, progress, and summary output",
    )
    return parser


def process_config_from_args(args: argparse.Namespace) -> ProcessConfig:
    """Translate CLI parsing concerns into the typed pipeline contract."""
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output is not None else default_output_path(input_path)
    return ProcessConfig(
        engine_path=Path(args.engine),
        input_path=input_path,
        output_path=output_path,
        gpu_id=args.gpu_id,
        cuda_wait=args.cuda_wait,
        max_frames=args.max_frames,
        warmup_frames=args.warmup_frames,
        log_interval=args.log_interval,
        profile=args.profile,
        profile_json_path=Path(args.profile_json) if args.profile_json is not None else None,
        result_json_path=Path(args.result_json) if args.result_json is not None else None,
        progress_jsonl_path=(
            Path(args.progress_jsonl) if args.progress_jsonl is not None else None
        ),
        benchmark_lifecycle_path=(
            Path(args.benchmark_lifecycle_json)
            if args.benchmark_lifecycle_json is not None
            else None
        ),
        bitrate_mbps=args.bitrate_mbps,
        codec=cast(
            Literal["h264", "hevc"],
            args.codec or ("hevc" if args.hdr_mode == "preserve" else "h264"),
        ),
        hdr_mode=args.hdr_mode,
        engine_manifest_path=args.engine_manifest,
        verbose=args.verbose,
        quiet=args.quiet,
    )


@contextmanager
def _report_stdout() -> Generator[TextIO, None, None]:
    """Reserve stdout for reports before loading SDKs that log directly to fd 1."""
    sys.stdout.flush()
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as reports:
        os.dup2(2, 1)
        try:
            yield reports
        finally:
            try:
                sys.stdout.flush()
                ctypes.CDLL(None).fflush(None)  # Drain native stdio before restoring fd 1.
            finally:
                os.dup2(reports.fileno(), 1)


def _exit_on_sigterm(signum: int, _frame: object) -> Never:
    # Let the pipeline unwind without a second SIGTERM interrupting cleanup.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(128 + signum)


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    owns_sigterm = (
        argv is None
        and threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    )
    try:
        if owns_sigterm:
            signal.signal(signal.SIGTERM, _exit_on_sigterm)
        config = process_config_from_args(args)
        with _report_stdout() as stdout:
            from trtvideo.pipelines.nvcodec import NvcodecPipeline

            NvcodecPipeline(config, stdout=stdout).run()
    except PipelineError as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    finally:
        if owns_sigterm:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)


if __name__ == "__main__":
    main()
