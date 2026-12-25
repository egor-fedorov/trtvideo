"""Stable outputs of host workflow steps, independent of the checkout path."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from benchmarks.scripts.campaign.core import (
    CONFIG_NAME,
    EVENT_LOG_NAME,
    IMPLEMENTATIONS,
    PARTICIPANTS,
    campaign_steps,
)
from benchmarks.scripts.contracts.winner_quality import verify_product_output_files
from benchmarks.scripts.diagnostics.nsight_evidence import verify_nsight_evidence
from benchmarks.scripts.quality.preflight_tas import PreflightError, validate_preflight_summary
from benchmarks.scripts.runtime import docker
from benchmarks.scripts.runtime.io import (
    read_json_object,
    read_json_snapshot,
    read_verified_json,
    sha256_file,
    verify_file,
)
from benchmarks.scripts.tuning.evidence import RepositoryEvidence
from benchmarks.scripts.tuning.rank import InferenceEvidence, TuningEvidenceError, product_failures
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
        "profile-nsight": (f"{job.output_dir or job.directory('nsight')}/manifest.json",),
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


def _verify_gate(root: Path, path: Path, report: dict[str, Any]) -> None:
    """The producing quality step owns the canonical capture directory layout."""
    if path.name == "product-output-parity.json":
        verify_product_output_files(report, resolve=lambda name: _local(root, name))
        return

    def capture(relative: str, record: dict[str, Any]) -> None:
        manifest = _local(path.parent, f"{relative}/manifest.json")
        value = read_verified_json(
            manifest, sha256=record["capture_manifest_sha256"], label="Capture", error=ValueError
        )
        if not isinstance(value["artifacts"], list) or not value["artifacts"]:
            raise ValueError(f"Missing tensor artifacts: {manifest}")
        for tensor in value["artifacts"]:
            verify_file(_local(manifest.parent, tensor["path"]), tensor["sha256"])

    stage = "inference" if path.name == "inference-parity.json" else "production"
    capture("production/trtvideo", report["reference"])
    comparisons = {item["implementation"]: item for item in report["comparisons"]}
    for name in ("vstrt", "tas"):
        capture(f"{stage}/{name}", comparisons[IMPLEMENTATIONS[name]])


def _verify_preflight(root: Path, report: dict[str, Any], *, need_video: bool) -> None:
    try:
        validate_preflight_summary(report)
    except PreflightError as exc:
        raise ValueError(str(exc)) from exc
    # Each profile pins its own files. Shared controls are pinned by their owner.
    for profile in report["profiles"].values():
        result = profile["result"]
        verify_file(_local(root, result["path"]), result["sha256"])
        artifacts = profile["artifacts"]
        if not isinstance(artifacts, list) or any(
            record not in artifacts for record in profile["evidence"].values()
        ):
            raise ValueError(f"Incomplete preflight evidence: {result['path']}")
        for record in artifacts:
            path = _local(root, record["path"])
            if need_video or path.suffix.lower() != ".mp4":
                verify_file(path, record["sha256"])


def _sweep_receipt(root: Path, directory: Path) -> dict[str, str]:
    """Quality may replace winners, but never the underlying measurements."""
    selection = read_json_object(directory / "selection.json", error=ValueError)
    search = selection["search"]
    path = _local(root, search["path"])
    if path != directory / "search-state.json":
        raise ValueError(f"Unexpected search state: {path}")
    verify_file(path, search["sha256"])
    receipt = {search["path"]: search["sha256"]}
    for key, stage in (("reconnaissance", "reconnaissance"), ("candidates", "confirmation")):
        if not selection[key]:
            raise ValueError(f"Missing {stage} evidence: {directory}")
        for candidate in selection[key]:
            evidence = candidate["evidence"]
            name = evidence["suite"]
            suite_path = _local(root, name)
            expected = (
                directory / "candidates" / candidate["implementation"] / candidate["candidate_id"]
            )
            if suite_path != expected / stage / "performance/suite.json":
                raise ValueError(f"Unexpected candidate suite: {suite_path}")
            suite = read_verified_json(
                suite_path, sha256=evidence["suite_sha256"], label=stage, error=ValueError
            )
            receipt[name] = evidence["suite_sha256"]
            if not suite["runs"]:
                raise ValueError(f"Empty candidate suite: {suite_path}")
            for index, (run, digest) in enumerate(
                zip(suite["runs"], evidence["run_sha256"], strict=True), 1
            ):
                manifest = _local(root, run["manifest"])
                if manifest != suite_path.parent / f"run-{index:02d}/manifest.json":
                    raise ValueError(f"Unexpected candidate run: {manifest}")
                verify_file(manifest, digest)
                receipt[run["manifest"]] = digest
    limits = search["resource_limits"]
    for limit in [limits["vstrt"], search.get("cuda_graph_resource_limit"), *limits["tas"]]:
        if limit is not None:
            for field in ("suite", "run_manifest"):
                receipt[limit[field]] = sha256_file(_local(root, limit[field]))
            verify_file(_local(root, limit["stderr"]), limit["stderr_sha256"])
    return receipt


def _exclusion_receipt(
    root: Path, directory: Path, selection: dict[str, Any], job: Job
) -> dict[str, str]:
    """Bind the final promotion to the rejection list and each failing report."""
    index = directory / "disqualifications.json"
    excluded = selection["disqualifications"]
    if not excluded and not index.exists():
        return {}
    doc, digest = read_json_snapshot(index, error=ValueError)
    expected = [{"candidate_id": key, **record} for key, record in sorted(excluded.items())]
    if doc["schema_version"] != 1 or doc["entries"] != expected:
        raise ValueError(f"Disqualifications differ from the final selection: {index}")
    receipt = {index.relative_to(root).as_posix(): digest}
    candidates = {c["candidate_id"]: c for c in selection["candidates"]}
    for key, rejection in excluded.items():
        name = rejection["evidence"]
        path = _local(root, name)
        report, receipt[name] = read_json_snapshot(path, error=ValueError)
        tensor = report["document_type"] == "inference-parity"
        try:
            if tensor:
                evidence = InferenceEvidence(
                    RepositoryEvidence(root),
                    read_json_object(root / job.manifest, error=ValueError),
                    job.variant,
                    selection["tas_preflight"],
                    {k: c["execution_profile"] for k, c in candidates.items()},
                )
                failures = evidence.failures(path, report)
                if key not in path.parent.parent.name.split("__"):
                    raise ValueError(f"Disqualification changed candidate: {name}")
            elif report["document_type"] == "product-output-parity":
                failures = product_failures(report)
            else:
                raise ValueError(f"Unexpected disqualification report: {name}")
        except TuningEvidenceError as exc:
            raise ValueError(f"Invalid disqualification: {name}: {exc}") from exc
        if (
            report["status"] != "invalid"
            or failures.get(candidates[key]["implementation"]) != rejection["reason"]
        ):
            raise ValueError(f"Disqualification changed: {name}")
        if not tensor:
            verify_product_output_files(report, resolve=lambda path: _local(root, path))
    return receipt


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

    def verify(name: str, digest: str, expected: Path) -> None:
        child = _local(root, name)
        if child != path.parent / expected:
            raise ValueError(f"Unexpected campaign artifact: {name}")
        verify_file(child, digest)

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
    for key, record in quality.items():
        child = read_verified_json(
            _local(root, record["report"]), sha256=record["sha256"], label=key, error=ValueError
        )
        if key == "product_output":
            verify_product_output_files(child, resolve=lambda name: _local(root, name))


def step_receipt(
    root: Path, op: str, job: Job, *, need_preflight_video: bool = True
) -> dict[str, str]:
    if op == "run-tuned-sweep":
        return _sweep_receipt(root, _local(root, job.directory("tuning")))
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
        elif op == "profile-nsight":
            report, receipt[name] = read_json_snapshot(path, error=ValueError)
            verify_nsight_evidence(
                report, directory=path.parent, resolve=lambda name: _local(root, name)
            )
        elif op == "quality-gates":
            report, receipt[name] = read_json_snapshot(path, error=ValueError)
            _verify_gate(root, path, report)
        elif op == "preflight-tas-quality":
            report, receipt[name] = read_json_snapshot(path, error=ValueError)
            _verify_preflight(root, report, need_video=need_preflight_video)
        elif op == "run-tuned-quality" and path.name == "selection.json":
            selection, receipt[name] = read_json_snapshot(path, error=ValueError)
            receipt.update(_exclusion_receipt(root, path.parent, selection, job))
        elif op == "run-tuned-quality" and path.name == "final-quality.json":
            report, receipt[name] = read_json_snapshot(path, error=ValueError)
            link = report["selection"]
            if (
                _local(root, link["path"]) != path.parent / "selection.json"
                or receipt[link["path"]] != link["sha256"]
            ):
                raise ValueError(f"Winner quality changed selection: {path}")
            for key in ("inference_parity", "preprocessing_diagnostic", "product_output"):
                record = report["quality"][key]
                child = _local(root, record["path"])
                gate = read_verified_json(
                    child, sha256=record["sha256"], label=key, error=ValueError
                )
                _verify_gate(root, child, gate)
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
