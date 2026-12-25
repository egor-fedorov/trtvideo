"""Build and execute complete benchmark workflows from shared host operations."""

from __future__ import annotations

import fcntl
import json
import shlex
import subprocess
import sys
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.scripts.workflow import operations
from benchmarks.scripts.workflow.matrix import DEFAULT_MATRIX, WorkflowMatrix
from benchmarks.scripts.workflow.operations import Job
from benchmarks.scripts.workflow.receipts import step_receipt
from benchmarks.scripts.workflow.retry import archive_attempt
from trtvideo.artifacts import write_atomic_text

GOALS = ("project", "comparative", "tuned", "diagnostics")
COMPARATIVE_PROFILE = "upstream-default"
SMOKE_ARGS = (
    "--frames 120 --warmup-frames 24 --runs 1 "
    "--extra-runs 0 --idle-seconds 0 --skip-bitrate-validation"
)


class WorkflowError(RuntimeError):
    """Raised when a complete workflow cannot be planned or resumed safely."""


@dataclass(frozen=True)
class WorkflowOptions:
    """User-selected workflow scope."""

    goal: str
    workload_key: str | None = None
    variant_name: str | None = None
    gpu_id: int = 0
    resume: bool = False

    def validate(self) -> None:
        if self.goal not in GOALS:
            raise WorkflowError(f"Unknown workflow goal: {self.goal}")
        if self.gpu_id < 0:
            raise WorkflowError("GPU id must be non-negative")


@dataclass(frozen=True)
class Step:
    """One resumable low-level operation."""

    key: str
    label: str
    operation: str
    job: Job
    retry_outputs: tuple[Path, ...] = ()


def build_plan(*, root: Path, matrix: WorkflowMatrix, options: WorkflowOptions) -> tuple[Step, ...]:
    options.validate()
    selections = matrix.select(workload_key=options.workload_key, variant_name=options.variant_name)
    jobs = {s.key: Job.selected(s, options.gpu_id) for s in selections}
    workloads = {s.workload.key: jobs[s.key] for s in selections}
    first = jobs[selections[0].key]
    participants = (
        ("trtvideo", "vstrt", "tas") if options.goal in {"tuned", "comparative"} else ("trtvideo",)
    )
    steps = []

    def retry(*directories: str) -> tuple[Path, ...]:
        return tuple(root / name for name in directories) if options.resume else ()

    for who in participants:
        op = "build" if who == "trtvideo" else f"build-{who}"
        key = "benchmark" if who == "trtvideo" else who
        steps.append(Step(f"build:{key}", f"Build {key} image", op, first))
    for model, job in workloads.items():
        for op in ("prepare", "verify"):
            steps.append(Step(f"assets:{model}:{op}", f"{op} {model} assets", op, job))
    for key, job in jobs.items():
        for name in ("project", "tas") if "tas" in participants else ("project",):
            steps.append(
                Step(
                    f"engine:{key}:{name}",
                    f"Build {name} engine on {key}",
                    f"build-{name}-engine",
                    job,
                )
            )
    for key, job in jobs.items():
        for who in participants:
            name = "project" if who == "trtvideo" else who
            dest = f"artefacts/benchmarks/workflows/smoke/{options.goal}/{key}/{who}"
            steps.append(
                Step(
                    f"smoke:{key}:{name}",
                    f"Smoke-test {who} on {key}",
                    f"run-{who}",
                    replace(job, output_dir=dest, args=tuple(SMOKE_ARGS.split())),
                    retry(dest),
                )
            )
    if options.goal == "tuned":
        for stage, op in (
            ("preflight", "preflight-tas-quality"),
            ("sweep", "run-tuned-sweep"),
            ("quality", "run-tuned-quality"),
            ("campaign", "run-tuned-campaign"),
        ):
            for key, job in jobs.items():
                steps.append(
                    Step(
                        f"tuned:{stage}:{key}",
                        f"{op} on {key}",
                        op,
                        replace(job, profile="tuned", resume=options.resume),
                    )
                )
        for model, job in workloads.items():
            if {s.variant.name for s in selections if s.workload.key == model} == {"720p", "1080p"}:
                steps.append(
                    Step(
                        f"tuned:matrix:{model}",
                        f"Verify tuned matrix for {model}",
                        "verify-tuned-matrix",
                        job,
                    )
                )
    elif options.goal == "comparative":
        for stage, op in (("quality", "quality-gates"), ("campaign", "run-comparative")):
            for key, job in jobs.items():
                steps.append(
                    Step(
                        f"{stage}:{COMPARATIVE_PROFILE}:{key}",
                        f"{op} on {key}",
                        op,
                        replace(job, resume=options.resume),
                        retry(job.directory("tensor"), job.directory("product"))
                        if op == "quality-gates"
                        else (),
                    )
                )
    elif options.goal == "project":
        steps.extend(
            Step(
                f"project:{key}",
                f"Benchmark project on {key}",
                "run-trtvideo",
                job,
                retry(job.directory("trtvideo")),
            )
            for key, job in jobs.items()
        )
    else:
        steps.extend(
            Step(
                f"diagnostics:trtexec:{key}",
                f"Run trtexec on {key}",
                "run-trtexec",
                job,
                retry(job.directory("trtexec")),
            )
            for key, job in jobs.items()
        )
        key = f"{matrix.nsight_workload}-{matrix.nsight_variant}"
        if key in jobs:
            steps.append(
                Step(
                    f"diagnostics:nsight:{key}",
                    f"Capture Nsight trace on {key}",
                    "profile-nsight",
                    jobs[key],
                    retry(jobs[key].directory("nsight")),
                )
            )
    keys = [step.key for step in steps]
    if len(keys) != len(set(keys)):
        raise WorkflowError("Workflow plan contains duplicate step keys")
    return tuple(steps)


@dataclass
class WorkflowState:
    """Append-only logical completion state for one exact workflow context."""

    path: Path
    context: dict[str, Any]
    completed_steps: list[dict[str, Any]]

    @classmethod
    def open(
        cls,
        path: Path,
        *,
        context: dict[str, Any],
        resume: bool,
    ) -> WorkflowState:
        if not path.exists():
            if resume:
                raise WorkflowError(f"Resume state does not exist: {path}")
            return cls(path=path, context=context, completed_steps=[])
        if not resume:
            raise WorkflowError(f"Workflow state exists; use --resume or remove it: {path}")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise WorkflowError(f"Cannot read workflow state {path}: {exc}") from exc
        if not isinstance(value, dict) or value.get("schema_version") != 3:
            raise WorkflowError(f"Invalid or legacy workflow state; cannot resume: {path}")
        if value.get("context") != context:
            raise WorkflowError("Workflow state does not match current selection")
        completed = value.get("completed_steps")
        if not isinstance(completed, list) or not all(
            isinstance(item, dict)
            and isinstance(item.get("key"), str)
            and isinstance(item.get("completed_at"), str)
            and isinstance(item.get("receipt"), dict)
            and bool(item["receipt"])
            and all(isinstance(v, str) and v for v in item["receipt"].values())
            for item in completed
        ):
            raise WorkflowError("Workflow state has invalid completed steps")
        return cls(path=path, context=context, completed_steps=completed)

    @property
    def completed_keys(self) -> set[str]:
        return {item["key"] for item in self.completed_steps}

    @contextmanager
    def locked(self, plan: Sequence[Step], root: Path) -> Generator[None, None, None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Lock a stable sibling: publishing the journal replaces its inode.
        with self.path.with_name(self.path.name + ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise WorkflowError(f"Workflow already running: {self.path}") from exc
            current = self.open(self.path, context=self.context, resume=bool(self.completed_steps))
            if current.completed_steps != self.completed_steps:
                raise WorkflowError(f"Workflow state changed before locking: {self.path}")
            if [s.key for s in plan[: len(self.completed_steps)]] != [
                r["key"] for r in self.completed_steps
            ]:
                raise WorkflowError("Completed steps do not match workflow plan")
            # A partial plan may end at preflight. Only completed winner quality
            # proves that no further selection will need the shared controls.
            completed_quality = {
                step.job.directory("tuning")
                for step in plan[: len(self.completed_steps)]
                if step.operation == "run-tuned-quality"
            }
            for step, record in zip(plan, self.completed_steps, strict=False):
                actual = _receipt(
                    step,
                    root,
                    need_preflight_video=step.job.directory("tuning") not in completed_quality,
                )
                expected = record["receipt"]
                for key in actual.keys() | expected.keys():
                    if actual.get(key) != expected.get(key):
                        raise WorkflowError(f"{step.key}: completed output changed: {key}")
            yield

    def complete(self, key: str, receipt: dict[str, str]) -> None:
        completed = [
            *self.completed_steps,
            {
                "key": key,
                "receipt": receipt,
                # datetime.UTC is unavailable on the supported Python 3.10 host.
                "completed_at": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
            },
        ]
        document = {
            "schema_version": 3,
            "context": self.context,
            "completed_steps": completed,
        }
        write_atomic_text(
            self.path, json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        self.completed_steps = completed


def _receipt(step: Step, root: Path, *, need_preflight_video: bool = True) -> dict[str, str]:
    try:
        return step_receipt(
            root, step.operation, step.job, need_preflight_video=need_preflight_video
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise WorkflowError(f"{step.key}: cannot verify completed output: {exc}") from exc


CommandExecutor = Callable[[Step, Path], None]


def execute_command(step: Step, root: Path) -> None:
    code = operations.run(root, step.operation, step.job)
    if code:
        raise subprocess.CalledProcessError(code, step.operation)


def run_plan(
    plan: Sequence[Step],
    *,
    root: Path,
    state: WorkflowState | None,
    dry_run: bool,
    matrix_path: str = DEFAULT_MATRIX,
    executor: CommandExecutor = execute_command,
) -> None:
    """Execute or print a workflow plan, persisting only successful steps."""
    if state is None and not dry_run:
        raise WorkflowError("Workflow execution requires a journal")
    with state.locked(plan, root) if state is not None and not dry_run else nullcontext():
        _run_steps(plan, root, state, dry_run, matrix_path, executor)


def _run_steps(
    plan: Sequence[Step],
    root: Path,
    state: WorkflowState | None,
    dry_run: bool,
    matrix_path: str,
    executor: CommandExecutor,
) -> None:
    completed = state.completed_keys if state is not None else set()
    for index, step in enumerate(plan, start=1):
        prefix = f"[{index}/{len(plan)}]"
        if step.key in completed:
            print(f"{prefix} SKIP {step.label}", flush=True)
            continue
        print(f"{prefix} {step.label}", flush=True)
        job = step.job
        # Resume the workflow, not a campaign that has never been started.
        if (
            step.operation == "run-comparative"
            and job.resume
            and not (root / (job.output_dir or job.directory("campaign"))).exists()
        ):
            job = replace(job, resume=False)
            step = replace(step, job=job)
        argv = [
            sys.executable,
            "-m",
            "benchmarks",
            "step",
            step.operation,
            "--root",
            str(root),
            "--matrix",
            matrix_path,
            "--manifest",
            job.manifest,
            "--variant",
            job.variant,
            "--engine",
            job.engine,
            "--tas-engine",
            job.tas_engine,
            "--onnx",
            job.onnx,
            "--contract",
            job.contract,
            "--gpu-id",
            str(job.gpu_id),
            "--profile",
            job.profile,
        ]
        if job.workload:
            argv += ["--workload", job.workload]
        if job.output_dir:
            argv += ["--output-dir", job.output_dir]
        if job.resume:
            argv += ["--resume"]
        if job.args:
            argv += ["--", *job.args]
        print("  " + shlex.join(argv), flush=True)
        if dry_run:
            continue
        for directory in step.retry_outputs:
            archive_attempt(directory)
        executor(step, root)
        assert state is not None
        state.complete(step.key, _receipt(step, root))
