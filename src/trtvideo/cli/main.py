"""Backward-compatible command dispatcher for the trtvideo executable."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int | None:
    """Dispatch subcommands or preserve the processing CLI."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments:
        command, *args = arguments
        prog = f"trtvideo {command}"
        if (
            command in {"export-onnx", "prepare-onnx"}
            and os.environ.get("TRTVIDEO_IMAGE_VARIANT") == "production"
        ):
            print(
                f"ERROR: {prog} requires the model-tools image. "
                "Use ghcr.io/egor-fedorov/trtvideo-model-tools.",
                file=sys.stderr,
            )
            return 2
        match command:
            case "demo":
                from trtvideo.cli import demo

                return demo.main(args)
            case "doctor":
                from trtvideo.cli import doctor

                return doctor.main(args)
            case "compatibility-report":
                from trtvideo.cli import compatibility_report

                return compatibility_report.main(args)
            case "compatibility-check":
                from trtvideo.cli import compatibility_check

                return compatibility_check.main(args)
            case "build-engine":
                from trtvideo.cli import build_engine

                build_engine.main(args, prog=prog)
                return None
            case "prepare-onnx":
                from trtvideo.cli import prepare_onnx

                prepare_onnx.main(args, prog=prog)
                return None
            case "export-onnx":
                from trtvideo.cli import export_onnx

                export_onnx.main(args, prog=prog)
                return None
            case "prepare-compatibility-input":
                from trtvideo.cli import prepare_compatibility_input

                return prepare_compatibility_input.main(args, prog=prog)

    from trtvideo.cli.process import main as process_main

    # Preserve argv=None so only the standalone CLI takes ownership of SIGTERM.
    process_main(argv)
    return None


if __name__ == "__main__":
    raise SystemExit(main())
