"""Validate the index of a privacy-reviewed hardware publication."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from benchmarks.scripts.runtime.io import read_json_object, read_verified_json

RESULT_TYPES = {
    "tuned": "published_tuned_results",
    "diagnostics": "published_diagnostic_results",
}


class ResultIndexError(RuntimeError):
    """A published result is missing or disagrees with its index."""


def require_publishable(document: dict[str, Any], label: str) -> None:
    if document.get("status") != "valid" or document.get("publishable") is not True:
        raise ResultIndexError(f"Result is not valid and publishable: {label}")


def _read_result(directory: Path, entry: dict[str, Any], result_id: str) -> dict[str, Any]:
    label = f"{directory / 'index.json'}: {result_id}"
    path = directory / f"{result_id}.json"
    if entry.get("file") != path.name:
        raise ResultIndexError(f"{label} must reference {path.name}")
    require_publishable(entry, label)
    result = read_verified_json(
        path, sha256=entry.get("sha256"), label=label, error=ResultIndexError
    )
    if result.get("document_type") != RESULT_TYPES[result_id]:
        raise ResultIndexError(f"{label} has the wrong document_type in {path.name}")
    require_publishable(result, str(path))

    scope = result.get("scope")
    if not isinstance(scope, dict) or scope.get("source_dirty") is not False:
        raise ResultIndexError(f"Missing clean measurement scope: {path}")
    for field, pattern in (
        ("measurement_revision", r"[0-9a-f]{40}"),
        ("date_utc", r"[0-9]{4}-[0-9]{2}-[0-9]{2}"),
    ):
        value = entry.get(field)
        if (
            not isinstance(value, str)
            or not re.fullmatch(pattern, value)
            or scope.get(field) != value
        ):
            raise ResultIndexError(f"{label} has invalid or inconsistent {field}")
    return result


def read_indexed_results(directory: Path) -> dict[str, dict[str, Any]]:
    """Return only the documents decoded from the bytes verified against index.json."""
    path = directory / "index.json"
    index = read_json_object(path, error=ResultIndexError)
    if (
        index.get("document_type") != "published_result_index"
        or index.get("schema_version") != 3
        or index.get("status") != "valid"
    ):
        raise ResultIndexError(f"Invalid published result index: {path}")

    entries = index.get("result_sets")
    if not isinstance(entries, list):
        raise ResultIndexError(f"Expected a result_sets list: {path}")
    results = {}
    for entry in entries:
        result_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(result_id, str) or result_id not in RESULT_TYPES:
            raise ResultIndexError(f"Unknown result set ID {result_id!r}: {path}")
        if result_id in results:
            raise ResultIndexError(f"Duplicate result set ID {result_id!r}: {path}")
        results[result_id] = _read_result(directory, entry, result_id)
    missing = RESULT_TYPES.keys() - results.keys()
    if missing:
        raise ResultIndexError(f"Missing result sets {sorted(missing)}: {path}")
    return results
