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
FRAME_ARM = "blocking-frame"
FRAME_ARMS = (*POLICIES, FRAME_ARM)
FRAME_VS_AUTO = {**THRESHOLDS, "min_cpu_wins": 5}
FRAME_VS_BLOCKING = {
    "realesrgan": FRAME_VS_AUTO,
    "span": {**THRESHOLDS, "min_median_cpu_cores_saved": -0.05, "min_cpu_wins": 0},
}
# Do not override the conversion backend or set CUDA flags in the probe.
# Check the actual current context on the processing thread before process exit.
_RUN_CLI = """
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
CHILD = sdr.CHILD_SETUP + _RUN_CLI
# Install the prototype only in the third child. Leave both shipping paths intact.
FRAME_CHILD = (
    sdr.CHILD_SETUP
    + """
processor = sdr_processor.FusedSdrFrameProcessor
preprocess = processor.preprocess
waits = 0
def wait_before_input(self, nv12_input):
    global waits
    self.runtime.synchronize()
    waits += 1
    return preprocess(self, nv12_input)
processor.preprocess = wait_before_input
"""
    + _RUN_CLI
    + """
flags_file.with_name("frame-waits.txt").write_text(str(waits))
"""
)


def plan(*, frame_wait: bool = False) -> list[tuple[str, int, int, tuple[str, ...]]]:
    # Prime every arm on both models before the first timed round.
    orders: list[tuple[str, ...]]
    if frame_wait:
        # All six permutations, with each order followed by its reverse.
        orders = [FRAME_ARMS]
        for i in range(len(FRAME_ARMS)):
            order = FRAME_ARMS[i:] + FRAME_ARMS[:i]
            orders.extend((order, order[::-1]))
    else:
        orders = [POLICIES if pair % 2 else POLICIES[::-1] for pair in range(PAIRS + 1)]
    return [
        (model, 17 if pair == 0 else frames, pair, order)
        for pair, order in enumerate(orders)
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
    child, cli_policy = (FRAME_CHILD, "blocking") if policy == FRAME_ARM else (CHILD, policy)
    row = sdr.trial(
        nv,
        gpu,
        engine,
        work,
        work.parent / "warm-cache",
        sdr.FUSED,
        frames,
        child_args=[child, str(flags_file), "--cuda-wait", cli_policy],
    )
    flags = int(flags_file.read_text())
    # CU_CTX_SCHED_MASK ignores unrelated bits such as CU_CTX_MAP_HOST.
    if flags & 7 != {"auto": 0, "blocking": 4}[cli_policy]:
        raise ValueError(f"{work}: unexpected CUDA context flags {flags} for {policy}")
    if policy == FRAME_ARM:
        row["frame_waits"] = int((work / "frame-waits.txt").read_text())
        if row["frame_waits"] != frames:
            raise ValueError(f"{work}: expected one stream wait per frame")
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


def _compare(
    pairs: list[dict[str, dict[str, Any]]],
    control: str,
    candidate: str,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    saved, changes = [], []
    for pair in pairs:
        baseline, test = pair[control], pair[candidate]
        saved.append(baseline["cpu_cores"] - test["cpu_cores"])
        changes.append(100 * (baseline["wall_ns"] - test["wall_ns"]) / test["wall_ns"])
    wins = sum(delta > 0 for delta in saved)
    return {
        "paired_cpu_cores_saved": saved,
        "median_cpu_cores_saved": median(saved),
        "cpu_wins": wins,
        "paired_fps_change_pct": changes,
        "median_fps_change_pct": median(changes),
        "passed": (
            median(saved) >= thresholds["min_median_cpu_cores_saved"]
            and wins >= thresholds["min_cpu_wins"]
            and median(changes) >= -thresholds["max_median_fps_loss_pct"]
        ),
    }


def summarize(
    pairs: list[dict[str, dict[str, Any]]], *, frame_wait_model: str | None = None
) -> dict[str, Any]:
    arms, count = (FRAME_ARMS, 6) if frame_wait_model else (POLICIES, PAIRS)
    if len(pairs) != count or any(set(pair) != set(arms) for pair in pairs):
        raise ValueError("Incomplete CUDA wait pairs")
    for pair in pairs:
        for row in pair.values():
            if not all(
                math.isfinite(row[k]) and row[k] > 0 for k in ("wall_ns", "cpu_cores", "fps")
            ):
                raise ValueError("Invalid process timing")
    medians = {
        arm: {k: median(pair[arm][k] for pair in pairs) for k in ("fps", "cpu_cores")}
        for arm in arms
    }
    if not frame_wait_model:
        return {"medians": medians, **_compare(pairs, "auto", "blocking", THRESHOLDS)}
    vs_auto = _compare(pairs, "auto", FRAME_ARM, FRAME_VS_AUTO)
    vs_blocking = _compare(pairs, "blocking", FRAME_ARM, FRAME_VS_BLOCKING[frame_wait_model])
    return {
        "medians": medians,
        "vs_auto": vs_auto,
        "vs_blocking": vs_blocking,
        "passed": vs_auto["passed"] and vs_blocking["passed"],
    }


def run(nv: ModuleType, engines: dict[str, Path], dest: Path, *, frame_wait: bool = False) -> bool:
    if os.environ.get("CUDA_LAUNCH_BLOCKING", "0") != "0":
        raise ValueError("Unset CUDA_LAUNCH_BLOCKING before comparing host wait policies")
    dest = dest.resolve()
    with sdr.dedicated_gpu(nv, dest) as (gpu, environment):
        identity = sources(engines)
        schedule = plan(frame_wait=frame_wait)
        dest.mkdir(parents=True)
        write_json(
            dest / "protocol.json",
            {
                **environment,
                "sources": identity,
                "plan": schedule,
                "thresholds": (
                    {"vs_auto": FRAME_VS_AUTO, "vs_blocking": FRAME_VS_BLOCKING}
                    if frame_wait
                    else THRESHOLDS
                ),
                "required_backend": sdr.FUSED,
                "max_gap_ms": sdr.THRESHOLDS["max_gap_ms"],
                "cpu_cores": "child tree user + system seconds / spawn-to-exit seconds",
            },
        )
        hashes: dict[tuple[str, int], str] = {}
        results: dict[str, list[dict[str, dict[str, Any]]]] = {name: [] for name in FRAMES}
        total = sum(len(order) for _, _, _, order in schedule)
        i = 0
        for model, frames, pair, order in schedule:
            rows = {}
            for arm in order:
                i += 1
                phase = f"pair-{pair}" if pair else "smoke"
                if frame_wait and pair:
                    phase = f"round-{pair}"
                work = dest / f"{model}-{phase}-{arm}"
                print(f"[{i}/{total}] {work.name} ({frames} frames)", flush=True)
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
        summaries = {
            model: summarize(pairs, frame_wait_model=model if frame_wait else None)
            for model, pairs in results.items()
        }
        passed = all(result["passed"] for result in summaries.values())
        write_json(dest / "decision.json", {"models": summaries, "passed": passed})
        for model, summary in summaries.items():
            comparisons = (
                {f"{FRAME_ARM} vs {p}": summary[f"vs_{p}"] for p in POLICIES}
                if frame_wait
                else {"blocking vs auto": summary}
            )
            for label, result in comparisons.items():
                print(
                    f"{model} ({label}): {result['median_cpu_cores_saved']:.3f} CPU cores saved, "
                    f"{result['median_fps_change_pct']:+.2f}% FPS"
                )
        print(f"{'PASS' if passed else 'BELOW TARGET'}: {dest / 'decision.json'}")
        return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--span-engine", type=Path, required=True)
    parser.add_argument("--realesrgan-engine", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--frame-wait",
        action="store_true",
        help="Also test blocking with a stream wait before each fused SDR input.",
    )
    args = parser.parse_args()
    engines = {"span": args.span_engine.resolve(), "realesrgan": args.realesrgan_engine.resolve()}
    try:
        nv = importlib.import_module("pynvml")
    except ModuleNotFoundError:
        parser.error("Use a native GPU environment with the benchmark dependency group")
    try:
        return 0 if run(nv, engines, args.output_dir, frame_wait=args.frame_wait) else 1
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, nv.NVMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
