"""Verify and publish downloads whose byte length and digest are known."""

import os
import shutil
import urllib.request
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory

from trtvideo.artifacts import sha256_file


def matches_pin(path: Path, *, size_bytes: int, sha256: str) -> bool:
    return path.is_file() and path.stat().st_size == size_bytes and sha256_file(path) == sha256


def download_verified(
    path: Path, *, url: str, user_agent: str, size_bytes: int, sha256: str
) -> None:
    """Replace the destination only after a complete, verified download."""
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / path.name
        try:
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=8 * 1024 * 1024)
        except HTTPException as exc:
            raise OSError(f"Incomplete HTTP download: {exc}") from exc
        if not matches_pin(partial, size_bytes=size_bytes, sha256=sha256):
            raise OSError("downloaded file failed size/SHA256 verification")
        os.replace(partial, path)
