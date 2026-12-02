import hashlib

import pytest

from trtvideo.artifacts import sha256_file


@pytest.mark.parametrize(
    "data", [b"", b"x" * (1024 * 1024) + b"tail"], ids=["empty", "multi-block"]
)
def test_sha256_covers_the_entire_file(tmp_path, data):
    path = tmp_path / "asset"
    path.write_bytes(data)
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_missing_file_is_not_an_empty_digest(tmp_path):
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "absent")
