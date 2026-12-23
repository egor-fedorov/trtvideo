"""Standard-library file and JSON I/O shared by host and container commands."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """Hash a file without loading large benchmark assets into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, digest: str) -> None:
    """Check a linked artifact without loading its contents into memory."""
    if not path.is_file() or sha256_file(path) != digest:
        raise ValueError(f"Artifact missing or changed: {path}")


def _read_bytes(path: Path, error: type[Exception]) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise error(f"Cannot read JSON {path}: {exc}") from exc


def _json_object(data: bytes, path: Path, error: type[Exception]) -> dict[str, Any]:
    try:
        value = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise error(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise error(f"Expected a JSON object in {path}")
    return value


def read_json_object(path: Path, *, error: type[Exception]) -> dict[str, Any]:
    return _json_object(_read_bytes(path, error), path, error)


def read_json_snapshot(path: Path, *, error: type[Exception]) -> tuple[dict[str, Any], str]:
    """Return the document and a digest of the bytes actually parsed."""
    data = _read_bytes(path, error)
    return _json_object(data, path, error), hashlib.sha256(data).hexdigest()


def read_verified_json(
    path: Path, *, sha256: object, label: str, error: type[Exception]
) -> dict[str, Any]:
    """Hash and decode the same bytes; a missing digest never disables verification."""
    data = _read_bytes(path, error)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise error(f"{label} SHA256 changed or is missing: {path}")
    return _json_object(data, path, error)


def _serialize(value: dict[str, Any]) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Write deterministic human-readable JSON."""
    data = _serialize(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")


def write_json_target(value: dict[str, Any], target: str | None) -> None:
    """Write a plan to a file or stdout; a missing target defaults to stdout."""
    if target is None or target == "-":
        sys.stdout.write(_serialize(value))
        return
    write_json(Path(target), value)


def write_summary_target(path: str | None, summary: dict[str, Any]) -> None:
    """Optionally mirror a canonical suite summary to a file or stdout."""
    if path is not None:
        write_json_target(summary, path)
