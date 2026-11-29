"""Preregistered experimental shapes and acceptance rules. No GPU imports."""

import hashlib
import json
from pathlib import Path
from statistics import median
from typing import Any

SMALL = (1, 3, 720, 1280)
LARGE = (1, 3, 1080, 1920)
SIZES = {"720p": SMALL, "1080p": LARGE}
MODES = ("A", "B", "C")
PLANS = ("A-720p", "A-1080p", "B", "C")


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def profiles(plan: str) -> list[list[list[int]]]:
    if plan in ("A-720p", "A-1080p"):
        return []
    if plan == "B":
        return [[list(s)] * 3 for s in SIZES.values()]
    if plan == "C":
        return [[list(SMALL), list(SMALL), list(LARGE)]]
    raise ValueError(f"Unknown experimental plan: {plan}")


def declaration(plan: str) -> dict[str, Any]:
    if plan not in PLANS:
        raise ValueError(f"Unknown experimental plan: {plan}")
    sizes = [SIZES[plan[2:]]] if plan.startswith("A-") else list(SIZES.values())
    return {
        "version": 1,
        "plan": plan,
        "input": "input",
        "output": "output",
        "dtype": "fp32",
        "scale": 2,
        "alignment": 2,
        "allowed": [list(s) for s in sizes],
        "profiles": profiles(plan),
    }


def select(contract: dict[str, Any], shape: tuple[int, ...]) -> int:
    plan = contract.get("plan")
    if plan not in PLANS or contract != declaration(plan):
        raise ValueError("Invalid experimental shape declaration")
    if list(shape) not in contract["allowed"]:
        raise ValueError(f"Unsupported shape {shape}; {plan} accepts {contract['allowed']}")
    return int(plan == "B" and shape == LARGE)


def load_declaration(engine: Path, shape: tuple[int, ...]) -> tuple[dict[str, Any], int]:
    evidence = json.loads(Path(f"{engine}.json").read_text())
    if evidence.get("engine_sha256") != sha(engine):
        raise ValueError("Stale sidecar: engine SHA-256 does not match")
    if evidence.get("onnx_sha256") != sha(engine.parent / "span.mixed.onnx"):
        raise ValueError("Stale sidecar: ONNX SHA-256 does not match")
    contract = evidence.get("contract")
    if not isinstance(contract, dict) or contract.get("plan") != engine.stem:
        raise ValueError("Invalid experimental shape declaration")
    return contract, select(contract, shape)


def classify(rows: list[dict[str, Any]], mode: str, *, final: bool) -> dict[str, Any]:
    """Compare paired rounds. Never turn unresolved noise or invalid telemetry into a pass."""
    summaries: dict[str, dict[str, Any]] = {}
    for size in SIZES:
        pairs: dict[int, dict[str, dict[str, Any]]] = {}
        for row in rows:
            if row["size"] == size and row["mode"] in ("A", mode):
                pair = pairs.setdefault(row["round"], {})
                if row["mode"] in pair:
                    raise ValueError("Duplicate experimental measurement")
                pair[row["mode"]] = row
        expected = 5 if final else 3
        if set(pairs) != set(range(1, expected + 1)) or any(
            set(p) != {"A", mode} for p in pairs.values()
        ):
            raise ValueError(f"Expected {expected} complete paired rounds for {size}")
        valid = all(r["valid"] and r["peak_pid_mib"] for p in pairs.values() for r in p.values())
        if not valid:
            summaries[size] = {"status": "inconclusive"}
            continue
        metrics = {}
        ambiguous = False
        passed = True
        for metric, cutoff in (("fps", 0.97), ("peak_pid_mib", 1.10)):
            ref = [p["A"][metric] for p in pairs.values()]
            cand = [p[mode][metric] for p in pairs.values()]
            ratios = [c / r for c, r in zip(cand, ref, strict=True)]
            ratio = median(cand) / median(ref)
            ambiguous |= min(ratios) < cutoff < max(ratios)
            if metric == "fps":
                ambiguous |= any((max(v) - min(v)) / median(v) > 0.05 for v in (ref, cand))
            passed &= ratio >= cutoff if metric == "fps" else ratio <= cutoff
            metrics[metric] = {"median_ratio": ratio, "paired_range": [min(ratios), max(ratios)]}
        status = (
            ("inconclusive" if final else "repeat") if ambiguous else ("pass" if passed else "fail")
        )
        summaries[size] = {"status": status, **metrics}
    return summaries
