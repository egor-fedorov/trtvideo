"""Stable outputs of host workflow steps, independent of the checkout path."""

from __future__ import annotations

import subprocess
from pathlib import Path

from benchmarks.scripts.runtime import docker
from benchmarks.scripts.runtime.io import read_json_object, read_json_snapshot, sha256_file
from benchmarks.scripts.workflow.operations import RUNNERS, Job


def _outputs(root: Path, op: str, job: Job) -> tuple[str, ...]:
    if op in ("prepare", "verify"):
        manifest = read_json_object(root / job.manifest, error=ValueError)
        return (manifest["lock_path"],)
    if op in ("build-project-engine", "build-tas-engine"):
        engine = job.tas_engine if op == "build-tas-engine" else job.engine
        return (engine, f"{engine}.json")
    runner = op.removeprefix("run-")
    if runner in RUNNERS:
        directory = job.output_dir or job.directory(runner)
        files = (
            ("suite.json", "engine.json", "assets.json") if runner == "trtexec" else ("suite.json",)
        )
        return tuple(f"{directory}/{name}" for name in files)
    tuning = job.directory("tuning")
    return {
        "profile-nsight": (f"{job.directory('nsight')}/manifest.json",),
        "quality-gates": (
            f"{job.directory('tensor')}/inference-parity.json",
            f"{job.directory('tensor')}/preprocessing-diagnostic.json",
            f"{job.directory('product')}/product-output-parity.json",
        ),
        "run-comparative": (f"{job.directory('campaign')}/campaign.json",),
        "preflight-tas-quality": (f"{tuning}/tas-preflight/preflight.json",),
        # Winner quality may legitimately reselect candidates after a failed gate.
        "run-tuned-sweep": (f"{tuning}/search-state.json",),
        "run-tuned-quality": (f"{tuning}/selection.json", f"{tuning}/final-quality.json"),
        "run-tuned-campaign": (f"{tuning}/final-campaign.json",),
        "verify-tuned-matrix": (tuning.removesuffix("-" + job.variant) + "-matrix.json",),
    }[op]


def step_receipt(root: Path, op: str, job: Job) -> dict[str, str]:
    if op in ("build", "build-vstrt", "build-tas"):
        image = docker.IMAGES["trtvideo" if op == "build" else op.removeprefix("build-")]
        try:
            image_id = docker.output(
                "docker", "image", "inspect", "--format", "{{.Id}}", image, root=root
            )
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"Cannot inspect image {image}") from exc
        return {image: image_id}

    def local(name: str) -> Path:
        path = root / name
        if Path(name).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Output outside repository: {name}")
        return path

    receipt = {}
    for name in _outputs(root, op, job):
        path = local(name)
        if path.name == "suite.json" or op == "verify":
            report, receipt[name] = read_json_snapshot(path, error=ValueError)
            if op == "verify":
                for asset in report["assets"]:
                    if sha256_file(local(asset["path"])) != asset["sha256"]:
                        raise ValueError(f"Asset changed: {asset['path']}")
            else:
                if report.get("status") != "valid":
                    raise ValueError(f"Invalid suite: {name}")
                for run in report.get("runs", []):
                    manifest = run["manifest"]
                    receipt[manifest] = sha256_file(local(manifest))
        else:
            receipt[name] = sha256_file(path)
    return receipt
