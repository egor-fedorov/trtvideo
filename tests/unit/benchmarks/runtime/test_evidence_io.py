import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.scripts.runtime.io import (
    read_verified_json,
    write_json_target,
    write_summary_target,
)


def test_verified_report_decodes_only_the_bytes_it_hashed(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    original = b'{"revision":"original"}\n'
    path.write_bytes(original)
    read = Path.read_bytes

    def replace_after_read(target):
        data = read(target)
        target.write_bytes(b'{"revision":"other"}')
        return data

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    result = read_verified_json(
        path, sha256=hashlib.sha256(original).hexdigest(), label="report", error=ValueError
    )
    assert result == {"revision": "original"}
    assert read(path) == b'{"revision":"other"}'


@pytest.mark.parametrize("data", [b"[]", b"null", b"{", b'{"x":"\xff"}'])
def test_matching_digest_is_not_proof_of_a_json_object(tmp_path, data):
    path = tmp_path / "report.json"
    path.write_bytes(data)
    with pytest.raises(RuntimeError, match="JSON"):
        read_verified_json(
            path, sha256=hashlib.sha256(data).hexdigest(), label="report", error=RuntimeError
        )


@pytest.mark.parametrize("writer", ["plan", "summary"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_json_does_not_replace_evidence_or_print_partial_json(
    tmp_path, capsys, writer, bad
):
    def write(target, value):
        if writer == "plan":
            write_json_target(value, target)
        else:
            write_summary_target(target, value)

    path = tmp_path / "report.json"
    write(str(path), {"valid": True})
    for target in (str(path), "-"):
        with pytest.raises(ValueError):
            write(target, {"a": "prefix", "z": [bad]})
    assert json.loads(path.read_text()) == {"valid": True}
    assert capsys.readouterr().out == ""
