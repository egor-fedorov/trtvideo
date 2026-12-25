"""Executable operations shared by workflows, tuning and individual CLI steps."""

from __future__ import annotations

import shlex
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from benchmarks.scripts.diagnostics.nsight_evidence import NSIGHT_FRAMES
from benchmarks.scripts.runtime import docker
from benchmarks.scripts.runtime.io import write_json
from benchmarks.scripts.workflow.matrix import Selection

RUNNERS = ("trtvideo", "vstrt", "tas", "trtexec")
OPERATIONS = (
    "build",
    "build-vstrt",
    "build-tas",
    "prepare",
    "verify",
    "build-project-engine",
    "build-tas-engine",
    *(f"run-{name}" for name in RUNNERS),
    "plan-vstrt",
    "plan-tas",
    "plan-trtexec",
    "plan-nsight",
    "profile-nsight",
    "quality-gates",
    "tensor-quality",
    "product-output-parity",
    "preflight-tas-quality",
    "run-tuned-sweep",
    "run-tuned-quality",
    "run-tuned-campaign",
    "verify-tuned-matrix",
    "rank-tuned",
    "aggregate-campaign",
    "run-comparative",
    "publish-tuned",
    "publish-diagnostics",
)


@dataclass(frozen=True)
class Job:
    manifest: str
    variant: str
    engine: str
    tas_engine: str
    onnx: str = ""
    contract: str = ""
    gpu_id: int = 0
    profile: str = "upstream-default"
    resume: bool = False
    output_dir: str = ""
    tensor_dir: str = ""
    product_dir: str = ""
    tensor_control: str = ""
    product_control: str = ""
    vstrt_args: tuple[str, ...] = ()
    tas_args: tuple[str, ...] = ()
    args: tuple[str, ...] = ()
    quality_args: tuple[str, ...] = (
        "--frames",
        "1000",
        "--runs",
        "1",
        "--extra-runs",
        "0",
        "--idle-seconds",
        "0",
        "--keep-outputs",
    )
    cache: str = docker.TIMING_CACHE
    idle_seconds: float = 10
    source_dir: str = ""
    workload: str = ""

    @classmethod
    def selected(cls, s: Selection, gpu_id: int) -> Job:
        return cls(
            s.workload.manifest,
            s.variant.name,
            s.variant.engine,
            s.variant.tas_engine,
            s.variant.onnx,
            s.workload.tuning_contract,
            gpu_id,
            workload=s.workload.key,
        )

    @property
    def name(self) -> str:
        return f"{Path(self.manifest).stem}-{self.variant}"

    def directory(self, kind: str) -> str:
        base = "artefacts/benchmarks"
        prefix = {
            "trtvideo": "project",
            "nsight": "diagnostics/nsight",
            "trtexec": "diagnostics/trtexec",
            "campaign": f"comparative/campaigns/{self.profile}",
            "tuning": "comparative/tuning",
            "tensor": f"comparative/quality/model-space/{self.profile}",
            "product": f"comparative/quality/product-output/{self.profile}",
        }.get(kind, f"comparative/per-implementation/{self.profile}/{kind}")
        return f"{base}/{prefix}/{self.name}"

    def options(self, who: str) -> tuple[str, ...]:
        return self.vstrt_args if who == "vstrt" else self.tas_args if who == "tas" else ()

    def model(self, who: str) -> str:
        return self.tas_engine if who == "tas" else self.engine


def module(name: str, *argv: str) -> list[str]:
    return ["python3", "-m", f"benchmarks.scripts.{name}", *argv]


def _suite(root: Path, op: str, job: Job) -> int:
    who = op.split("-")[-1]
    planning = op.startswith("plan-")
    image = docker.IMAGES.get(who, docker.IMAGES["trtvideo"])
    args = [
        "--manifest",
        f"/app/{job.manifest}",
        "--variant",
        job.variant,
        "--engine",
        f"/app/{job.model(who)}",
        "--gpu-id",
        "0",
        "--output-dir",
        f"/app/{job.output_dir or job.directory(who)}",
    ]
    inputs = ("models",) if who == "trtexec" else ("models", "videos")
    files = []
    if planning:
        # Use the image's runner, not host Python modules layered over its installed runtime.
        files.append(job.manifest)
        mounts = [f"{name}:ro" for name in inputs if (root / name).is_dir()]
        if who != "nsight":
            files.append("benchmarks/implementations.json")
        # A stdout plan does not create host directories. Persist explicitly requested JSON.
        if any(
            (arg == "--json" and job.args[i + 1 : i + 2] not in ((), ("-",)))
            or (arg.startswith("--json=") and arg != "--json=-")
            for i, arg in enumerate(job.args)
        ):
            mounts.append("artefacts")
    else:
        mounts = ["artefacts", *(name if who == "trtvideo" else f"{name}:ro" for name in inputs)]
    if who not in {"nsight", "trtvideo"}:
        args += ["--implementations", "/app/benchmarks/implementations.json"]
    if who == "trtexec":
        args += ["--onnx", f"/app/{job.onnx}"]
    if who in {"tas", "vstrt"}:
        args += ["--execution-profile", job.profile]
    if who == "nsight":
        args += ["--frames", str(NSIGHT_FRAMES)]
    if planning:
        args += ["--dry-run"]
    command = module(
        "diagnostics.nsight" if who == "nsight" else f"runners.{who}",
        *args,
        *job.args,
        *job.options(who),
    )
    return docker.container(
        root,
        image,
        command,
        mounts=mounts,
        read_only_files=files,
        gpu_id=None if planning else job.gpu_id,
        identity=not planning or who == "nsight",
        offline=who == "tas",
        timeout=not planning and who != "nsight",
    )


def _quality(root: Path, op: str, job: Job) -> int:
    tensor = job.tensor_dir or job.directory("tensor")
    product = job.product_dir or job.directory("product")
    tc, pc = job.tensor_control or tensor, job.product_control or product
    common = ["--manifest", f"/app/{job.manifest}", "--variant", job.variant]

    def capture(who: str, stage: str) -> int:
        argv = [
            *common,
            "--engine",
            f"/app/{job.model(who)}",
            "--gpu-id",
            "0",
            "--execution-profile",
            job.profile,
            "--output-dir",
            f"/app/{tensor}/{stage}/{who}",
        ]
        if who != "trtvideo":
            argv += [
                "--implementation",
                who,
                "--implementations",
                "/app/benchmarks/implementations.json",
            ]
        if who == "vstrt":
            argv += ["--script", "/app/benchmarks/vstrt/upscale.vpy"]
        if stage == "inference":
            argv += ["--shared-input-manifest", f"/app/{tc}/production/trtvideo/manifest.json"]
        name = "vspipe" if who == "vstrt" else who
        return docker.container(
            root,
            docker.IMAGES[who],
            module(f"quality.capture_{name}", *argv, *job.options(who)),
            mounts=("models:ro", "videos:ro", "artefacts"),
            gpu_id=job.gpu_id,
            identity=True,
            offline=who == "tas",
        )

    def compare(stage: str, ref: str, vs: str, tas: str, report: str) -> int:
        command = module(
            "quality.compare",
            stage,
            *common,
            "--reference",
            f"/app/{ref}/manifest.json",
            "--candidate",
            f"/app/{vs}/manifest.json",
            "--candidate",
            f"/app/{tas}/manifest.json",
            "--output",
            f"/app/{report}",
        )
        return docker.container(root, docker.IMAGES["trtvideo"], command, mounts=("artefacts",))

    if op != "product-output-parity":
        for stage in ("production", "inference"):
            participants = (
                ("trtvideo", "vstrt", "tas") if stage == "production" else ("vstrt", "tas")
            )
            for who in ("tas",) if job.tensor_control else participants:
                if code := capture(who, stage):
                    return code
            diagnostic = stage == "production"
            if code := compare(
                "preprocessing" if diagnostic else "inference",
                f"{tc}/production/trtvideo",
                f"{tc}/{stage}/vstrt",
                f"{tensor}/{stage}/tas",
                f"{tensor}/"
                + ("preprocessing-diagnostic.json" if diagnostic else "inference-parity.json"),
            ):
                return code
    if op != "tensor-quality":
        for who in ("tas",) if job.product_control else ("trtvideo", "vstrt", "tas"):
            if code := _suite(
                root,
                f"run-{who}",
                replace(job, output_dir=f"{product}/{who}", args=job.quality_args),
            ):
                return code
        return compare(
            "product-output",
            f"{pc}/trtvideo/run-01",
            f"{pc}/vstrt/run-01",
            f"{product}/tas/run-01",
            f"{product}/product-output-parity.json",
        )
    return 0


def _campaign(root: Path, job: Job) -> int:
    from benchmarks.scripts.campaign.core import CampaignConfig
    from benchmarks.scripts.campaign.run import run_campaign

    directory = job.output_dir or job.directory("campaign")
    for engine in (job.engine, job.tas_engine):
        if not (root / engine).is_file():
            raise ValueError(f"Missing engine: {engine}")
    if docker.output("git", "status", "--porcelain", root=root):
        raise ValueError("Campaign requires a clean committed worktree")
    if (root / directory).exists() and not job.resume:
        raise ValueError(f"Campaign directory exists; use --resume: {directory}")
    revision = docker.output("git", "rev-parse", "HEAD", root=root)
    for image in docker.IMAGES.values():
        if docker.execute(
            [
                "docker",
                "run",
                "--rm",
                "-e",
                f"EXPECTED_REVISION={revision}",
                image,
                "sh",
                "-c",
                'test "$TRTVIDEO_BUILD_REVISION" = "$EXPECTED_REVISION" '
                '&& test "$TRTVIDEO_BUILD_DIRTY" = "0"',
            ],
            root,
        ):
            raise ValueError(f"{image} not built from clean revision {revision}")

    def round_run(who: str, index: int) -> int:
        dest = f"{directory}/{who}/round-{index:02d}"
        if (root / dest).exists():
            raise ValueError(f"Partial round must be archived before retry: {dest}")
        return _suite(
            root,
            f"run-{who}",
            replace(
                job,
                output_dir=dest,
                args=("--runs", "1", "--extra-runs", "0", "--idle-seconds", "0", "--keep-outputs"),
            ),
        )

    config = CampaignConfig.create(
        execution_profile=job.profile,
        implementation_arguments={who: shlex.join(job.options(who)) for who in ("vstrt", "tas")},
    )
    return run_campaign(
        root / directory,
        config=config,
        idle_seconds=job.idle_seconds,
        resume=job.resume,
        run_round=round_run,
        aggregate=lambda extra: _aggregate(root, job, extra),
    )


def _aggregate(root: Path, job: Job, extra: bool) -> int:
    args = [
        "--campaign-dir",
        f"/app/{job.output_dir or job.directory('campaign')}",
        "--root",
        "/app",
        "--idle-seconds",
        str(job.idle_seconds),
        "--execution-profile",
        job.profile,
    ]
    for flag, path in (
        ("inference", f"{job.tensor_dir or job.directory('tensor')}/inference-parity.json"),
        (
            "preprocessing",
            f"{job.tensor_dir or job.directory('tensor')}/preprocessing-diagnostic.json",
        ),
        (
            "product-output",
            f"{job.product_dir or job.directory('product')}/product-output-parity.json",
        ),
    ):
        if (root / path).is_file():
            args += [f"--{flag}-report", f"/app/{path}"]
    if extra:
        args.append("--request-extra-exit-code")
    return docker.container(
        root,
        docker.IMAGES["trtvideo"],
        module("campaign.aggregate", *args, *job.args),
        mounts=("benchmarks:ro", "artefacts"),
    )


def run(root: Path, op: str, job: Job) -> int:
    image = docker.IMAGES["trtvideo"]
    if op in ("build", "build-vstrt", "build-tas"):
        return docker.build(root, op.split("-")[-1] if "-" in op else "trtvideo")
    if op in ("prepare", "verify"):
        return docker.container(
            root,
            image,
            module(
                "workloads.prepare",
                op,
                "--manifest",
                f"/app/{job.manifest}",
                "--root",
                "/app",
                *job.args,
            ),
            mounts=("models", "videos", "benchmarks:ro"),
        )
    if op in ("build-project-engine", "build-tas-engine"):
        tas = op == "build-tas-engine"
        (root / job.model("tas" if tas else "trtvideo")).parent.mkdir(parents=True, exist_ok=True)
        if not tas:
            (root / job.cache).parent.mkdir(parents=True, exist_ok=True)
        args = (
            module(
                "workloads.build_tas_engine",
                "--manifest",
                f"/app/{job.manifest}",
                "--variant",
                job.variant,
                "--onnx",
                f"/app/{job.onnx}",
                "--output",
                f"/app/{job.tas_engine}",
                "--gpu-id",
                "0",
            )
            if tas
            else [
                "build-engine",
                "--gpu-id",
                "0",
                f"/app/{job.onnx}",
                "-o",
                f"/app/{job.engine}",
                "--timing-cache",
                f"/app/{job.cache}",
            ]
        )
        return docker.container(
            root,
            docker.IMAGES["tas"] if tas else image,
            [*args, *job.args],
            mounts=("models",),
            gpu_id=job.gpu_id,
            identity=tas,
            offline=tas,
        )
    if op in {*(f"run-{who}" for who in RUNNERS), "profile-nsight"} or op.startswith("plan-"):
        return _suite(root, op, job)
    if op in ("quality-gates", "tensor-quality", "product-output-parity"):
        return _quality(root, op, job)
    if op == "run-comparative":
        return _campaign(root, job)
    if op == "aggregate-campaign":
        return _aggregate(root, job, False)
    if op.startswith("publish-"):
        if not job.source_dir or not job.output_dir:
            raise ValueError("Publication requires --source-dir and --output (JSON file)")
        return docker.container(
            root,
            "trtvideo:dev",
            module(
                f"report.{op.replace('-', '_')}",
                "--source-dir",
                f"/app/{job.source_dir}",
                "--output",
                f"/app/{job.output_dir}",
                *job.args,
            ),
            mounts=(".",),
            env=("PYTHONPATH=/app",),
        )
    return _tuning(root, op, job)


def _tuning(root: Path, op: str, job: Job) -> int:
    report: dict[str, Any]
    if op == "preflight-tas-quality":
        from benchmarks.scripts.quality.preflight_tas import PreflightOptions, run_preflight

        report = run_preflight(
            PreflightOptions(
                root=root,
                manifest=root / job.manifest,
                variant=job.variant,
                engine=root / job.engine,
                tas_engine=root / job.tas_engine,
                gpu_id=job.gpu_id,
                output_dir=root / (job.output_dir or f"{job.directory('tuning')}/tas-preflight"),
            )
        )
    elif op.startswith("run-tuned-") or op == "rank-tuned":
        from benchmarks.scripts.tuning import workflow

        report = {
            "rank-tuned": workflow.rank_existing_sweep,
            "run-tuned-sweep": workflow.run_sweep,
            "run-tuned-quality": workflow.run_winner_quality,
            "run-tuned-campaign": workflow.run_winner_campaign,
        }[op](
            workflow.TuningOptions(
                root=root,
                manifest=root / job.manifest,
                variant=job.variant,
                engine=root / job.engine,
                tas_engine=root / job.tas_engine,
                gpu_id=job.gpu_id,
                contract=root / job.contract,
                resume=job.resume,
                sweep_dir=root / (job.output_dir or job.directory("tuning")),
            )
        )
    elif op == "verify-tuned-matrix":
        from benchmarks.scripts.tuning.matrix import REQUIRED_VARIANTS, verify_matrix
        from benchmarks.scripts.workloads.manifest import load_manifest

        report = verify_matrix(
            root=root,
            workload=load_manifest(root / job.manifest),
            campaign_reports={
                variant: root
                / replace(job, variant=variant).directory("tuning")
                / "final-campaign.json"
                for variant in REQUIRED_VARIANTS
            },
        )
        path = root / (
            job.output_dir
            or job.directory("tuning").removesuffix("-" + job.variant) + "-matrix.json"
        )
        write_json(path, report)
    else:
        raise ValueError(f"Unknown benchmark operation: {op}")
    print(f"{op}: {report['status']}", flush=True)
    return 0 if report["status"] == "valid" else 2
