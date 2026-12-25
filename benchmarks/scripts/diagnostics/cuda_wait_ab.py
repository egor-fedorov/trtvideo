"""Compare CUDA host wait policies on the shipping SDR path, not competitors."""

from __future__ import annotations

import argparse
import importlib
import math
import os
import subprocess
from pathlib import Path
from statistics import median
from types import ModuleType
from typing import Any

from benchmarks.scripts.diagnostics import sdr_ab as sdr
from benchmarks.scripts.runtime.io import sha256_file, write_json
from benchmarks.scripts.runtime.validation import OutputContract, validate_output

FRAMES = {"span": 1000, "realesrgan": 120}
POLICIES = ("auto", "blocking")
PAIRS = 4
THRESHOLDS = {
    "min_median_cpu_cores_saved": 0.2,
    "min_cpu_wins": 3,
    "max_median_fps_loss_pct": 3,
}
# Do not override the conversion backend or set CUDA flags in the probe.
# Check the actual current context on the processing thread before process exit.
CHILD = (
    sdr.CHILD_SETUP
    + """
flags_file = Path(sys.argv.pop(1))
from trtvideo.cli.main import main
status = main()
if status:
    raise SystemExit(status)
from cuda.bindings import driver
status, flags = driver.cuCtxGetFlags()
if status:
    raise RuntimeError(f"cuCtxGetFlags failed: {status}")
flags_file.write_text(str(flags))
"""
)


def plan() -> list[tuple[str, int, int, tuple[str, str]]]:
    # Prime both policies on both models before any timed pairs.
    return [
        (model, 17 if pair == 0 else frames, pair, POLICIES if pair % 2 else POLICIES[::-1])
        for pair in range(PAIRS + 1)
        for model, frames in FRAMES.items()
    ]


def sources(engines: dict[str, Path]) -> dict[str, dict[str, str]]:
    identities = {
        name: {**sdr.sources(path), "manifest_sha256": sha256_file(Path(f"{path}.json"))}
        for name, path in engines.items()
    }
    if len({item["engine_sha256"] for item in identities.values()}) != len(FRAMES):
        raise ValueError("Supply distinct SPAN and RealESRGAN engines")
    return identities


def trial(
    nv: ModuleType, gpu: Any, engine: Path, work: Path, policy: str, frames: int
) -> dict[str, Any]:
    flags_file = work / "context-flags.txt"
    row = sdr.trial(
        nv,
        gpu,
        engine,
        work,
        work.parent / "warm-cache",
        sdr.FUSED,
        frames,
        child_args=[CHILD, str(flags_file), "--cuda-wait", policy],
    )
    flags = int(flags_file.read_text())
    # CU_CTX_SCHED_MASK ignores unrelated bits such as CU_CTX_MAP_HOST.
    if flags & 7 != {"auto": 0, "blocking": 4}[policy]:
        raise ValueError(f"{work}: unexpected CUDA context flags {flags} for {policy}")
    contract = OutputContract(
        width=2560,
        height=1440,
        fps="24/1",
        frames=frames,
        target_bitrate_mbps=12 if frames > 17 else None,
    )
    validation = validate_output(work / "output.mp4", contract)
    write_json(work / "validation.json", validation)
    if not validation["valid"]:
        raise ValueError(f"{work}: invalid output: {validation['errors']}")
    return {**row, "policy": policy, "context_flags": flags}


def summarize(pairs: list[dict[str, dict[str, Any]]]) -> dict[str, Any]:
    if len(pairs) != PAIRS or any(set(pair) != set(POLICIES) for pair in pairs):
        raise ValueError("Incomplete CUDA wait pairs")
    saved, changes = [], []
    for pair in pairs:
        auto, blocking = pair["auto"], pair["blocking"]
        for row in (auto, blocking):
            if not all(math.isfinite(row[k]) and row[k] > 0 for k in ("wall_ns", "cpu_cores")):
                raise ValueError("Invalid process timing")
        saved.append(auto["cpu_cores"] - blocking["cpu_cores"])
        changes.append(100 * (auto["wall_ns"] - blocking["wall_ns"]) / blocking["wall_ns"])
    wins = sum(delta > 0 for delta in saved)
    return {
        "medians": {
            arm: {k: median(pair[arm][k] for pair in pairs) for k in ("fps", "cpu_cores")}
            for arm in POLICIES
        },
        "paired_cpu_cores_saved": saved,
        "median_cpu_cores_saved": median(saved),
        "cpu_wins": wins,
        "paired_fps_change_pct": changes,
        "median_fps_change_pct": median(changes),
        "passed": (
            median(saved) >= THRESHOLDS["min_median_cpu_cores_saved"]
            and wins >= THRESHOLDS["min_cpu_wins"]
            and median(changes) >= -THRESHOLDS["max_median_fps_loss_pct"]
        ),
    }


def run(nv: ModuleType, engines: dict[str, Path], dest: Path) -> bool:
    if os.environ.get("CUDA_LAUNCH_BLOCKING", "0") != "0":
        raise ValueError("Unset CUDA_LAUNCH_BLOCKING before comparing host wait policies")
    dest = dest.resolve()
    with sdr.dedicated_gpu(nv, dest) as (gpu, environment):
        identity = sources(engines)
        schedule = plan()
        dest.mkdir(parents=True)
        write_json(
            dest / "protocol.json",
            {
                **environment,
                "sources": identity,
                "plan": schedule,
                "thresholds": THRESHOLDS,
                "required_backend": sdr.FUSED,
                "max_gap_ms": sdr.THRESHOLDS["max_gap_ms"],
                "cpu_cores": "child tree user + system seconds / spawn-to-exit seconds",
            },
        )
        hashes: dict[tuple[str, int], str] = {}
        results: dict[str, list[dict[str, dict[str, Any]]]] = {name: [] for name in FRAMES}
        for i, (model, frames, pair, order) in enumerate(schedule, 1):
            rows = {}
            for arm in order:
                phase = f"pair-{pair}" if pair else "smoke"
                work = dest / f"{model}-{phase}-{arm}"
                print(f"[{i}/{len(schedule)}] {work.name} ({frames} frames)", flush=True)
                row = trial(nv, gpu, engines[model], work, arm, frames)
                write_json(work / "row.json", row)
                if row["processor_sha256"] != identity[model]["processor_sha256"]:
                    raise ValueError(f"SDR module changed: {work}")
                if nv.nvmlDeviceGetPowerManagementLimit(gpu) != environment["power_limit_mw"]:
                    raise ValueError(f"Power limit changed: {work}")
                if hashes.setdefault((model, frames), row["output_sha256"]) != row["output_sha256"]:
                    raise ValueError(f"Output mismatch: {work}")
                rows[arm] = row
            if pair:
                results[model].append(rows)
        if sources(engines) != identity:
            raise ValueError("Revision, inputs or engines changed")
        summaries = {model: summarize(pairs) for model, pairs in results.items()}
        passed = all(result["passed"] for result in summaries.values())
        write_json(dest / "decision.json", {"models": summaries, "passed": passed})
        for model, summary in summaries.items():
            print(
                f"{model}: {summary['median_cpu_cores_saved']:.3f} CPU cores saved, "
                f"{summary['median_fps_change_pct']:+.2f}% FPS"
            )
        print(f"{'PASS' if passed else 'BELOW TARGET'}: {dest / 'decision.json'}")
        return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--span-engine", type=Path, required=True)
    parser.add_argument("--realesrgan-engine", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    engines = {"span": args.span_engine.resolve(), "realesrgan": args.realesrgan_engine.resolve()}
    try:
        nv = importlib.import_module("pynvml")
    except ModuleNotFoundError:
        parser.error("Use a native GPU environment with the benchmark dependency group")
    try:
        return 0 if run(nv, engines, args.output_dir) else 1
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, nv.NVMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
