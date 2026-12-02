"""Run one complete benchmark goal across the canonical matrix."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from benchmarks.scripts.campaign.core import PARTICIPANTS
from benchmarks.scripts.contracts.numbers import is_finite_number
from benchmarks.scripts.runtime.io import sha256_file
from benchmarks.scripts.workflow import operations
from benchmarks.scripts.workflow.matrix import (
    DEFAULT_MATRIX,
    load_workflow_matrix,
)
from benchmarks.scripts.workflow.orchestrator import (
    COMPARATIVE_PROFILE,
    GOALS,
    WorkflowError,
    WorkflowOptions,
    WorkflowState,
    build_plan,
    run_plan,
)


def _require_supported_python() -> None:
    version = sys.version_info[:2]
    if not (3, 10) <= version < (3, 13):
        raise WorkflowError(
            "Benchmark workflows require host Python >=3.10,<3.13; "
            f"found {version[0]}.{version[1]}. Set HOST_PYTHON to a "
            "supported interpreter."
        )


def _git_output(root: Path, *arguments: str) -> str:
    try:
        result = subprocess.run(
            ("git", "-C", str(root), *arguments),
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise WorkflowError(f"Git command failed: {' '.join(arguments)}") from exc
    return result.stdout.strip()


def _repository_revision(root: Path) -> str:
    revision = _git_output(root, "rev-parse", "HEAD")
    if not revision:
        raise WorkflowError("Cannot determine repository revision")
    return revision


def _require_clean_worktree(root: Path) -> None:
    changes = _git_output(root, "status", "--porcelain")
    if changes:
        raise WorkflowError("Complete benchmark workflows require a clean committed worktree")


def _state_path(
    root: Path,
    *,
    options: WorkflowOptions,
    explicit: str | None,
) -> Path:
    if explicit is not None:
        path = Path(explicit)
        return path if path.is_absolute() else root / path
    scope = f"{options.workload_key or 'all'}-{options.variant_name or 'all'}"
    profile = COMPARATIVE_PROFILE if options.goal == "comparative" else "canonical"
    return root / "artefacts/benchmarks/workflows" / f"{options.goal}-{profile}-{scope}.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "goal", choices=(*GOALS, "step"), help="Use step --help for individual operations"
    )
    parser.add_argument(
        "--matrix",
        default=DEFAULT_MATRIX,
        help="Declarative workload/resolution matrix",
    )
    parser.add_argument(
        "--workload",
        default="all",
        help="Workload key from the matrix, or all",
    )
    parser.add_argument(
        "--variant",
        choices=["all", "720p", "1080p"],
        default="all",
    )
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the exact workflow state and underlying campaigns",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the complete ordered plan without checking or executing it",
    )
    parser.add_argument(
        "--state",
        default=None,
        help="Override the workflow state path",
    )
    parser.add_argument("--root", default=".")
    return parser


def _step(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks step", description="Run one benchmark operation"
    )
    parser.add_argument("operation", choices=operations.OPERATIONS)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--matrix", default=DEFAULT_MATRIX)
    parser.add_argument("--workload", default="realesrgan")
    parser.add_argument("--variant", choices=("720p", "1080p"), default="1080p")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--profile", choices=("upstream-default", "tuned"), default="upstream-default"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--idle-seconds", type=float, default=10)
    parser.add_argument("--dry-run", action="store_true")
    path_flags = (
        "manifest",
        "engine",
        "tas-engine",
        "onnx",
        "output-dir",
        "source-dir",
        "cache",
        "contract",
        "tensor-dir",
        "product-dir",
    )
    parser.add_argument(
        "--output", help="Publication or matrix JSON file, relative to the checkout"
    )
    for flag in path_flags:
        parser.add_argument("--" + flag, help="Path relative to the repository root")
    parser.add_argument("--requests")
    parser.add_argument("--vs-threads")
    parser.add_argument("--num-streams", type=int)
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction)
    parser.add_argument("--decode-method", choices=("cpu", "nvdec"))
    parser.add_argument("--writer", choices=("nelux", "ffmpeg"))
    index = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:index])
    root = args.root.resolve()
    if args.gpu_id < 0 or not is_finite_number(args.idle_seconds) or args.idle_seconds < 0:
        parser.error("--gpu-id and --idle-seconds must be finite and non-negative")
    (selection,) = load_workflow_matrix(root / args.matrix).select(
        workload_key=args.workload, variant_name=args.variant
    )
    paths = {
        k: v
        for k in (flag.replace("-", "_") for flag in path_flags)
        if (v := getattr(args, k)) is not None
    }
    if args.operation.startswith("publish-") or args.operation == "verify-tuned-matrix":
        if args.output_dir:
            parser.error("Use --output for a JSON file, not --output-dir")
        if args.output:
            paths["output_dir"] = args.output
    elif args.output:
        parser.error("--output is for publication and matrix JSON files")
    if args.output_dir and args.operation in {
        "quality-gates",
        "tensor-quality",
        "product-output-parity",
    }:
        parser.error("Use --tensor-dir and/or --product-dir to select quality output directories")
    if not args.operation.startswith("publish-"):
        for key in ("output_dir", "tensor_dir", "product_dir"):
            if key in paths and not (root / paths[key]).resolve().is_relative_to(
                root / "artefacts"
            ):
                parser.error(f"{key} must be inside artefacts/")
    if argv[index + 1 :] and args.operation not in {
        *(f"run-{who}" for who in operations.RUNNERS),
        "prepare",
        "verify",
        "build-project-engine",
        "build-tas-engine",
        "plan-vstrt",
        "plan-tas",
        "plan-nsight",
        "plan-trtexec",
        "profile-nsight",
        "aggregate-campaign",
        "publish-tuned",
        "publish-diagnostics",
    }:
        parser.error(f"{args.operation} does not accept trailing runner arguments")
    for path in paths.values():
        if (
            Path(path).is_absolute()
            or ".." in Path(path).parts
            or not (root / path).resolve().is_relative_to(root)
        ):
            parser.error(f"Path outside the checkout: {path}")
    vs = [
        x
        for k in ("requests", "num_streams", "vs_threads")
        if getattr(args, k) is not None
        for x in ("--" + k.replace("_", "-"), str(getattr(args, k)))
    ]
    if args.cuda_graph is not None:
        vs.append("--cuda-graph" if args.cuda_graph else "--no-cuda-graph")
    tas = [
        x
        for k in ("decode_method", "writer")
        if getattr(args, k)
        for x in ("--" + k.replace("_", "-"), getattr(args, k))
    ]
    job = replace(
        operations.Job.selected(selection, args.gpu_id),
        profile=args.profile,
        resume=args.resume,
        idle_seconds=args.idle_seconds,
        vstrt_args=tuple(vs),
        tas_args=tuple(tas),
        args=tuple(argv[index + 1 :]),
        **paths,
    )
    if args.dry_run:
        print(f"{args.operation}: {job}")
        return 0
    return operations.run(root, args.operation, job)


def main() -> None:
    try:
        if sys.argv[1:2] == ["step"]:
            if "--help" not in sys.argv[2:]:
                _require_supported_python()
            sys.exit(_step(sys.argv[2:]))
        args = build_parser().parse_args()
        _require_supported_python()
        root = Path(args.root).resolve()
        matrix_path = Path(args.matrix)
        if not matrix_path.is_absolute():
            matrix_path = root / matrix_path
        matrix = load_workflow_matrix(matrix_path)
        workload_key = None if args.workload == "all" else args.workload
        if workload_key is not None and workload_key not in matrix.workload_keys:
            raise WorkflowError(
                f"Unknown workload {workload_key!r}; expected one of "
                + ", ".join(matrix.workload_keys)
            )
        options = WorkflowOptions(
            goal=args.goal,
            workload_key=workload_key,
            variant_name=None if args.variant == "all" else args.variant,
            gpu_id=args.gpu_id,
            resume=args.resume,
        )
        plan = build_plan(root=root, matrix=matrix, options=options)
        selections = matrix.select(
            workload_key=options.workload_key,
            variant_name=options.variant_name,
        )
        selection_keys = [selection.key for selection in selections]
        revision = "dry-run" if args.dry_run else _repository_revision(root)
        context = {
            "goal": options.goal,
            "mode": (COMPARATIVE_PROFILE if options.goal == "comparative" else "canonical"),
            "gpu_id": options.gpu_id,
            "matrix_sha256": sha256_file(matrix_path),
            "repository_revision": revision,
            "selections": selection_keys,
            "participants": (
                list(PARTICIPANTS) if options.goal in {"comparative", "tuned"} else ["trtvideo"]
            ),
        }
        state_path = _state_path(
            root,
            options=options,
            explicit=args.state,
        )
        state = None
        if not args.dry_run:
            _require_clean_worktree(root)
            state = WorkflowState.open(
                state_path,
                context=context,
                resume=options.resume,
            )
        print(
            f"Workflow: {options.goal}; matrix: {', '.join(selection_keys)}; steps: {len(plan)}",
            flush=True,
        )
        if args.dry_run:
            print("Dry run: no commands or state changes will be made", flush=True)
        else:
            print(f"State: {state_path}", flush=True)
        run_plan(
            plan,
            root=root,
            matrix_path=args.matrix,
            state=state,
            dry_run=args.dry_run,
        )
    except (
        OSError,
        subprocess.CalledProcessError,
        RuntimeError,
        ValueError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
    print("Workflow completed successfully", flush=True)


if __name__ == "__main__":
    main()
