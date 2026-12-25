"""Run the self-contained GPU demo with an installed model export stack."""

import argparse
import os
import sys
from collections.abc import Sequence
from importlib.util import find_spec
from pathlib import Path

from trtvideo.cli.export_onnx import missing_export_modules
from trtvideo.demo import DemoError

_INSTALL_HINT = (
    "Install trtvideo[demo] with CPU PyTorch or use the "
    "ghcr.io/egor-fedorov/trtvideo-model-tools image."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trtvideo demo",
        description="Upscale a five-second sample with RealESRGAN.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(".demo"),
        help="Cache and output directory (default: .demo)",
    )
    parser.add_argument("--gpu-id", type=int, default=0, help="Visible CUDA GPU index (default: 0)")
    parser.add_argument("--force", action="store_true", help="Rebuild generated assets and engine")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.gpu_id < 0:
        parser.error("--gpu-id must be non-negative")
    if os.environ.get("TRTVIDEO_IMAGE_VARIANT") == "production":
        print(_INSTALL_HINT, file=sys.stderr)
        return 2
    try:
        missing = missing_export_modules()
        for module in (
            "onnxconverter_common",
            "tensorrt",
            "PyNvVideoCodec",
            "cvcuda",
            "cuda.bindings",
        ):
            if find_spec(module) is None:
                missing.append(module)
        if missing:
            print(
                f"Missing demo dependencies: {', '.join(missing)}. {_INSTALL_HINT}", file=sys.stderr
            )
            return 2

        from trtvideo.demo.workflow import run_demo

        paths = run_demo(args.root, gpu_id=args.gpu_id, force=args.force)
    except ImportError as exc:
        print(f"Cannot load a demo dependency: {exc}. {_INSTALL_HINT}", file=sys.stderr)
        return 2
    except (DemoError, OSError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    print("\nDemo completed and validated.")
    print(f"Output: {paths.output_video}")
    print(f"Report: {paths.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
