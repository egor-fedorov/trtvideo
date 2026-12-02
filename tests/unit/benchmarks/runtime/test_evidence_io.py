import hashlib
from pathlib import Path

import pytest

from benchmarks.scripts.runtime.io import read_verified_json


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
