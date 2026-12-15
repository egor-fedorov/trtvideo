"""Stable outputs of host workflow steps, independent of the checkout path."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from benchmarks.scripts.campaign.core import (
    CONFIG_NAME,
    EVENT_LOG_NAME,
    PARTICIPANTS,
    campaign_steps,
)
from benchmarks.scripts.runtime import docker
from benchmarks.scripts.runtime.io import (
    read_json_object,
    read_json_snapshot,
    read_verified_json,
    sha256_file,
)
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
        "run-comparative": (f"{job.output_dir or job.directory('campaign')}/campaign.json",),
        "preflight-tas-quality": (f"{tuning}/tas-preflight/preflight.json",),
        # Winner quality may legitimately reselect candidates after a failed gate.
        "run-tuned-sweep": (f"{tuning}/search-state.json",),
        "run-tuned-quality": (f"{tuning}/selection.json", f"{tuning}/final-quality.json"),
        "run-tuned-campaign": (f"{tuning}/final-campaign.json",),
        "verify-tuned-matrix": (tuning.removesuffix("-" + job.variant) + "-matrix.json",),
    }[op]


def _local(root: Path, name: str) -> Path:
    path = root / name
    if (
        Path(name).is_absolute()
        or ".." in Path(name).parts
        or not path.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError(f"Output outside repository: {name}")
    return path


def _verify_campaign(root: Path, path: Path, report: dict[str, Any]) -> None:
    """Follow the hashes already pinned by the journaled summary, without duplicating them."""
    if path.name == "final-campaign.json":
        if report.get("status") != "valid":
            raise ValueError(f"Invalid winner campaign: {path}")
        link = report["campaign"]
        campaign = _local(root, link["path"])
        if (
            campaign.name != "campaign.json"
            or campaign.parent.parent != path.parent / "winner-campaign"
        ):
            raise ValueError(f"Unexpected tuned campaign: {campaign}")
        report = read_verified_json(
            campaign, sha256=link["sha256"], label="Winner campaign", error=ValueError
        )
        path = campaign

    def verify(name: str, digest: str, expected: Path | None = None) -> None:
        child = _local(root, name)
        if expected is not None and child != path.parent / expected:
            raise ValueError(f"Unexpected campaign artifact: {name}")
        if sha256_file(child) != digest:
            raise ValueError(f"Campaign artifact changed: {name}")

    if report.get("status") != "valid":
        raise ValueError(f"Invalid campaign: {path}")
    rounds = report["rounds"]
    if not isinstance(rounds, list) or len(rounds) != report["parameters"]["rounds"]:
        raise ValueError(f"Incomplete campaign: {path}")
    for index, row in enumerate(rounds, 1):
        if (
            row["index"] != index
            or set(row["manifests"]) != set(PARTICIPANTS)
            or set(row["manifest_sha256"]) != set(PARTICIPANTS)
        ):
            raise ValueError(f"Invalid campaign round {index}: {path}")
    for step in campaign_steps(len(rounds)):
        row = rounds[step.round_index - 1]
        name = step.implementation
        verify(row["manifests"][name], row["manifest_sha256"][name], step.manifest_path)

    execution = report["execution"]
    for key, filename in (("config", CONFIG_NAME), ("event_log", EVENT_LOG_NAME)):
        verify(execution[key], execution[f"{key}_sha256"], Path(filename))
    quality = report["quality"]
    if not isinstance(quality, dict):
        raise ValueError(f"Invalid campaign quality references: {path}")
    for record in quality.values():
        verify(record["report"], record["sha256"])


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

    receipt = {}
    for name in _outputs(root, op, job):
        path = _local(root, name)
        if op in ("run-comparative", "run-tuned-campaign"):
            report, receipt[name] = read_json_snapshot(path, error=ValueError)
            _verify_campaign(root, path, report)
        elif path.name == "suite.json" or op == "verify":
            report, receipt[name] = read_json_snapshot(path, error=ValueError)
            if op == "verify":
                for asset in report["assets"]:
                    if sha256_file(_local(root, asset["path"])) != asset["sha256"]:
                        raise ValueError(f"Asset changed: {asset['path']}")
            else:
                if report.get("status") != "valid":
                    raise ValueError(f"Invalid suite: {name}")
                for run in report.get("runs", []):
                    manifest = run["manifest"]
                    receipt[manifest] = sha256_file(_local(root, manifest))
        else:
            receipt[name] = sha256_file(path)
    return receipt
