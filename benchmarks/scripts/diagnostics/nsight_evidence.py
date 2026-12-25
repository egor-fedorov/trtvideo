"""Verify raw Nsight evidence on the workflow host and in the publisher."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from benchmarks.scripts.contracts.benchmark import output_gop, video_timing_errors
from benchmarks.scripts.contracts.numbers import is_integer
from benchmarks.scripts.contracts.repeatability import valid_fingerprints
from benchmarks.scripts.runtime.io import sha256_file

NSIGHT_WORKLOAD = ("liveaction_span_madrid", "liveaction-span-madrid-v1", "1080p")
NSIGHT_FRAMES = 120
NSIGHT_FPS = "24/1"


def require_standalone_sqlite(path: Path, *, error: type[Exception] = ValueError) -> None:
    """The database digest cannot cover changes in a live journal."""
    for suffix in ("-wal", "-shm", "-journal"):
        if os.path.lexists(f"{path}{suffix}"):
            raise error(f"Nsight SQLite is not standalone: {path}{suffix}")


def validated_frames(frames: object, validation: object) -> int:
    """Use only the requested count confirmed by both the decoder and the muxer."""
    if not isinstance(validation, dict) or validation.get("valid") is not True:
        raise ValueError("Nsight output validation failed")
    checks = validation.get("checks")
    if not isinstance(checks, dict) or not checks or not all(v is True for v in checks.values()):
        raise ValueError("Nsight output checks are incomplete")
    if not is_integer(frames) or frames <= 0:
        raise ValueError("Nsight frames must be a positive integer")
    observed = validation.get("observed")
    for key in ("frame_count", "packet_count"):
        count = observed.get(key) if isinstance(observed, dict) else None
        if not is_integer(count) or count != frames:
            raise ValueError(f"Nsight frames differ from observed {key}")
    return frames


def capture_frames(frames: object, validation: object, command: object, *, fps: str) -> int:
    """Bind the byte-per-frame denominator to the invocation and decoded video."""
    count = validated_frames(frames, validation)
    if (
        not isinstance(command, list)
        or not all(isinstance(arg, str) for arg in command)
        or command.count("--max-frames") != 1
        or any(arg.startswith("--max-frames=") for arg in command)
    ):
        raise ValueError("Nsight frames require one --max-frames argument")
    index = command.index("--max-frames") + 1
    if index >= len(command) or command[index] != str(count):
        raise ValueError("Nsight frames differ from --max-frames")
    assert isinstance(validation, dict)
    contract = validation.get("contract")
    if not isinstance(contract, dict):
        raise ValueError("Nsight frames lack a validation contract")
    requested = contract.get("frames")
    if not is_integer(requested) or requested != count:
        raise ValueError("Nsight frames differ from the validation contract")
    if not valid_fingerprints(validation["observed"].get("luma_murmur3"), count):
        raise ValueError("Nsight frames lack matching luma fingerprints")
    gop = output_gop(fps)
    if (
        contract.get("fps") != fps
        or not is_integer(contract.get("gop_frames"))
        or contract["gop_frames"] != gop
    ):
        raise ValueError("Nsight validation contract differs from the workload cadence")
    errors = video_timing_errors(validation["observed"], frames=count, fps=fps, gop_frames=gop)
    if errors:
        raise ValueError(f"Nsight video timing differs from the workload: {errors}")
    return count


def nsight_hashes(
    trace: Path, sqlite: Path, *, digest: Callable[[Path], str] = sha256_file
) -> dict[str, str]:
    require_standalone_sqlite(sqlite)
    for label, path in (("trace", trace), ("SQLite", sqlite)):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Nsight {label} is missing or empty: {path}")
    return {"trace_sha256": digest(trace), "sqlite_sha256": digest(sqlite)}


def verify_nsight_evidence(
    manifest: dict[str, Any],
    *,
    directory: Path,
    resolve: Callable[[str], Path],
    digest: Callable[[Path], str] = sha256_file,
) -> tuple[int, Path, Path]:
    """Verify the canonical workflow capture before reading either artifact."""
    _, workload_id, variant = NSIGHT_WORKLOAD
    if manifest.get("workload_id") != workload_id or manifest.get("variant") != variant:
        raise ValueError("Wrong Nsight workload or variant")
    if manifest.get("benchmark_contract_version") != 2:
        raise ValueError("Wrong Nsight contract")
    if (
        manifest.get("document_type") != "nsight-diagnostic"
        or manifest.get("scope") != "diagnostic"
        or manifest.get("status") != "valid"
        or manifest.get("publishable") is not False
        or manifest.get("errors") != []
    ):
        raise ValueError("Nsight diagnostic is invalid")
    profile = manifest.get("profile")
    if (
        not isinstance(profile, dict)
        or not is_integer(profile.get("returncode"))
        or profile["returncode"] != 0
    ):
        raise ValueError("Nsight command failed")
    parameters = manifest.get("parameters")
    commands = manifest.get("commands")
    frames = capture_frames(
        parameters.get("frames") if isinstance(parameters, dict) else None,
        profile.get("output_validation"),
        commands.get("profile") if isinstance(commands, dict) else None,
        fps=NSIGHT_FPS,
    )
    if frames != NSIGHT_FRAMES:
        raise ValueError(f"Nsight frames must match the {NSIGHT_FRAMES}-frame workflow capture")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Nsight artifacts are missing")

    def artifact(key: str, suffix: str) -> Path:
        name = artifacts.get(key)
        if not isinstance(name, str) or not name:
            raise ValueError(f"Nsight {key} path is missing")
        path = resolve(name).resolve()
        if path.parent != directory.resolve() or path.suffix != suffix:
            raise ValueError(f"Unexpected Nsight {key} path: {name}")
        checksum = artifacts.get(f"{key}_sha256")
        if not isinstance(checksum, str) or len(checksum) != 64:
            raise ValueError(f"Nsight {key} SHA256 is missing or invalid: {name}")
        return path

    trace = artifact("trace", ".nsys-rep")
    sqlite = artifact("sqlite", ".sqlite")
    hashes = nsight_hashes(trace, sqlite, digest=digest)
    for key in ("trace", "sqlite"):
        if hashes[f"{key}_sha256"] != artifacts[f"{key}_sha256"]:
            raise ValueError(f"Nsight {key} SHA256 changed: {artifacts[key]}")
    return frames, trace, sqlite
