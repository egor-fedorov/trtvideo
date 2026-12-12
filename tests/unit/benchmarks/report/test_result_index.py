"""The index describes the exact published bytes, not just data used in plots."""

import json
from pathlib import Path

import pytest

from benchmarks.scripts.report.result_index import ResultIndexError, read_indexed_results
from benchmarks.scripts.runtime.io import sha256_file, write_json


@pytest.fixture
def index(tmp_path: Path):
    entries = []
    for result_id, doc_type, day in (
        ("diagnostics", "published_diagnostic_results", "2026-09-08"),
        ("tuned", "published_tuned_results", "2026-09-07"),
    ):
        path = tmp_path / f"{result_id}.json"
        metadata = {"measurement_revision": "a" * 40, "date_utc": day}
        status = {"status": "valid", "publishable": True}
        write_json(
            path,
            {
                "document_type": doc_type,
                "scope": {**metadata, "source_dirty": False},
                **status,
            },
        )
        entries.append(
            {
                "id": result_id,
                "file": path.name,
                "sha256": sha256_file(path),
                **metadata,
                **status,
            }
        )
    return {
        "document_type": "published_result_index",
        "schema_version": 3,
        "status": "valid",
        "result_sets": entries,
    }


def test_result_order_and_measurement_dates_are_independent(tmp_path, index):
    write_json(tmp_path / "index.json", index)
    results = read_indexed_results(tmp_path)
    assert results["tuned"]["scope"]["date_utc"] == "2026-09-07"
    assert results["diagnostics"]["scope"]["date_utc"] == "2026-09-08"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("document_type", "published_tuned_results"),
        ("schema_version", 2),
        ("status", "invalid"),
        ("result_sets", {}),
        ("result_sets", []),
        ("result_sets", [None]),
    ],
)
def test_invalid_index_header_or_entries(tmp_path, index, field, value):
    write_json(tmp_path / "index.json", {**index, field: value})
    with pytest.raises(ResultIndexError, match="index.json"):
        read_indexed_results(tmp_path)


@pytest.mark.parametrize("duplicate", [False, True])
def test_each_class_is_required_exactly_once(tmp_path, index, duplicate):
    entries = index["result_sets"]
    if duplicate:
        entries.append(entries[0])
    else:
        entries.pop()
    write_json(tmp_path / "index.json", index)
    with pytest.raises(ResultIndexError, match="Duplicate" if duplicate else "Missing"):
        read_indexed_results(tmp_path)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("id", "other", "Unknown"),
        ("file", "../diagnostics.json", "must reference"),
        ("file", "tuned.json", "must reference"),
        ("measurement_revision", "b" * 40, "measurement_revision"),
        ("date_utc", "2026-09-07", "date_utc"),
        ("status", "invalid", "not valid"),
        ("publishable", 1, "not valid"),
        ("sha256", None, "SHA256"),
    ],
)
def test_invalid_index_entry(tmp_path, index, field, value, error):
    index["result_sets"][0][field] = value
    write_json(tmp_path / "index.json", index)
    with pytest.raises(ResultIndexError, match=error):
        read_indexed_results(tmp_path)


@pytest.mark.parametrize("name", ["diagnostics.json", "tuned.json"])
def test_stale_digest_is_rejected_without_rewriting_the_index(tmp_path, index, name):
    path = tmp_path / name
    path.write_bytes(path.read_bytes() + b"\n")
    index_path = tmp_path / "index.json"
    write_json(index_path, index)
    before = index_path.read_bytes()
    with pytest.raises(ResultIndexError, match=f"SHA256.*{name}"):
        read_indexed_results(tmp_path)
    assert index_path.read_bytes() == before


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"document_type": "published_tuned_results"}, "document_type"),
        ({"status": "invalid"}, "not valid"),
        ({"publishable": False}, "not valid"),
        ({"scope": {"source_dirty": True}}, "clean measurement"),
        ({"scope": {"source_dirty": False}}, "measurement_revision"),
    ],
)
def test_correct_digest_does_not_make_an_invalid_result_publishable(tmp_path, index, change, error):
    entry = index["result_sets"][0]
    path = tmp_path / entry["file"]
    write_json(path, {**json.loads(path.read_bytes()), **change})
    entry["sha256"] = sha256_file(path)
    write_json(tmp_path / "index.json", index)
    with pytest.raises(ResultIndexError, match=error):
        read_indexed_results(tmp_path)
