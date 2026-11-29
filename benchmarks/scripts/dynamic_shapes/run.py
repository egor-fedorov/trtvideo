"""Local SPAN investigation. Not a publication runner or a production entry point."""

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from typing import Any

from benchmarks.scripts.dynamic_shapes.build import WORKLOAD
from benchmarks.scripts.dynamic_shapes.contract import MODES, PLANS, SIZES, classify, sha, write
from benchmarks.scripts.dynamic_shapes.measure import measure
from benchmarks.scripts.dynamic_shapes.quality import run_quality
from benchmarks.scripts.runtime.nvml import NvmlSampler


def identity() -> dict:
    workload = json.loads(WORKLOAD.read_text())
    lock = json.loads(Path(workload["lock_path"]).read_text())
    inputs = {v["path"]: v["sha256"] for v in lock["assets"] if v["kind"] == "input_video"}
    expected = {v["path"] for v in workload["clip"]["variants"]}
    if set(inputs) != expected or any(sha(Path(p)) != digest for p, digest in inputs.items()):
        raise ValueError("Madrid inputs do not match the asset lock")
    sampler = NvmlSampler(0)
    try:
        gpu = sampler.initialize()
        pynvml = importlib.import_module("pynvml")
        uuid = pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(0))
    finally:
        sampler.shutdown()
    source = hashlib.sha256()
    for root in ("src/trtvideo", "benchmarks/scripts"):
        for path in sorted(Path(root).rglob("*.py")):
            source.update(f"{path}:{sha(path)}\n".encode())
    return {
        "gpu": gpu,
        "gpu_fingerprint": hashlib.sha256(str(uuid).encode()).hexdigest(),
        "source_sha256": source.hexdigest(),
        "image": os.environ["TRTVIDEO_IMAGE_ID"],
        "revision": os.environ["TRTVIDEO_VCS_REF"],
        "inputs": inputs,
        "checkpoint_sha256": workload["model"]["source"]["sha256"],
    }


def run(output: Path, plans: Path, env: dict) -> None:
    output.mkdir(parents=True, exist_ok=False)
    if identity() != env:
        raise ValueError("Environment changed since build")
    write(output / "environment.json", env)
    builds = {plan: json.loads((plans / f"{plan}.engine.json").read_text()) for plan in PLANS}
    totals = {}
    for mode in MODES:
        subset = [v for p, v in builds.items() if p.split("-")[0] == mode]
        totals[mode] = {k: sum(v[k] for v in subset) for k in ("build_seconds", "plan_bytes")}
    result: dict[str, Any] = {
        "scope": "local diagnostic, not a canonical publication",
        "environment": env,
        "builds": builds,
        "build_totals": totals,
        "status": "incomplete",
    }
    write(output / "report.json", result)
    quality = run_quality(plans, output / "quality")
    result["quality"] = quality
    eligible = [m for m in ("B", "C") if all(quality[f"{s}/{m}"]["valid"] for s in SIZES)]
    rejected = {
        m: {s: {"status": "quality-failed", "errors": quality[f"{s}/{m}"]["errors"]} for s in SIZES}
        for m in ("B", "C")
        if m not in eligible
    }
    result["quality_disqualified"] = list(rejected)
    write(output / "report.json", result)
    if not eligible:
        result["status"] = "quality-failed"
        write(output / "report.json", result)
        raise ValueError("Quality gates failed; performance does not qualify")
    rows = []
    for idx in range(5):
        order = MODES[idx % 3 :] + MODES[: idx % 3]
        for size in SIZES:
            for mode in order:
                if mode != "A" and mode not in eligible:
                    continue
                print(f"Round {idx + 1}: {size} {mode}", flush=True)
                rows.append(measure(plans, output / "performance", size, mode, idx + 1, env["gpu"]))
                write(output / "rows.json", rows)
        if idx in (2, 4):
            comparison = {mode: classify(rows, mode, final=idx == 4) for mode in eligible}
            if not any(v["status"] == "repeat" for c in comparison.values() for v in c.values()):
                break
    if identity() != env:
        raise ValueError("Environment or source changed during the experiment")
    metrics = {}
    for size in SIZES:
        for mode in ("A", *eligible):
            matches = [r for r in rows if r["mode"] == mode and r["size"] == size]
            metrics[f"{size}/{mode}"] = {
                k: median(r[k] for r in matches) if all(r[k] is not None for r in matches) else None
                for k in ("fps", "startup_sec", "cpu_cores", "peak_pid_mib")
            }
    comparison.update(rejected)
    result.update(status="completed", comparison=comparison, medians=metrics, rounds=idx + 1)
    write(output / "report.json", result)
    print(json.dumps({"comparison": comparison, "medians": metrics}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    opts = p.parse_args()
    plans = opts.directory / "plans"
    plans.mkdir(parents=True, exist_ok=False)
    env = identity()
    write(plans / "environment.json", env)
    for stage in ("export", *PLANS):
        print(f"Build: {stage}", flush=True)
        with (plans / f"{stage}.build.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.scripts.dynamic_shapes.build",
                    str(plans),
                    stage,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    run(opts.directory / "measurement", plans, env)


if __name__ == "__main__":
    main()
