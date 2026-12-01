"""Preserve unfinished evidence before retrying an explicitly resumed step."""

from pathlib import Path
from uuid import uuid4


def archive_attempt(path: Path) -> None:
    if path.is_dir() and any(path.iterdir()):
        archive = path.parent / ".retries" / f"{path.name}-{uuid4().hex}"
        archive.parent.mkdir(exist_ok=True)
        path.rename(archive)
        print(f"Archived previous attempt: {archive}", flush=True)
