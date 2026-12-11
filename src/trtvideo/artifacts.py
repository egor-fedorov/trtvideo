"""Validate and publish related files without losing prior outputs on I/O errors."""

import hashlib
import os
import shutil
import stat
from collections.abc import Generator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO


def sha256_file(path: Path) -> str:
    """Return a file digest without loading the complete artifact into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def locked_directory(path: Path, *, wait: bool = True) -> Generator[None, None, None]:
    """Serialize cooperating publishers without creating or unlinking a lock file (Linux)."""
    import fcntl

    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise BlockingIOError(f"Another process is using {path}") from exc
        yield
    finally:
        os.close(fd)


def _replace_regular_file(staged: Path, path: Path) -> None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        pass  # The staged file already has the caller's normal umask.
    else:
        if not stat.S_ISREG(mode):
            raise OSError(f"Expected a regular file for report: {path}")
        staged.chmod(mode & 0o777)
    os.replace(staged, path)


def open_fresh_text(path: Path) -> TextIO:
    """Publish a new inode and keep streaming to it, never truncating an existing link."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trtvideo-stage-", dir=path.parent) as directory:
        staged = Path(directory) / "stream"
        stream = staged.open("x", encoding="utf-8")
        try:
            _replace_regular_file(staged, path)
        except BaseException:
            stream.close()
            raise
        return stream


def write_atomic_text(path: Path, text: str) -> None:
    """Replace one regular file with complete UTF-8 text; concurrent writers stage separately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trtvideo-stage-", dir=path.parent) as directory:
        staged = Path(directory) / "document"
        staged.write_text(text, encoding="utf-8")
        _replace_regular_file(staged, path)


def validate_destinations(outputs: Sequence[Path], inputs: Sequence[Path]) -> None:
    seen = {path.resolve() for path in inputs}
    for path in outputs:
        resolved = path.resolve()
        overlaps = any(
            resolved.is_relative_to(other) or other.is_relative_to(resolved) for other in seen
        )
        if path.exists():
            overlaps |= any(other.exists() and path.samefile(other) for other in seen)
        if overlaps or path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Invalid or overlapping output destination: {path}")
        seen.add(resolved)


@contextmanager
def staged_outputs(outputs: Sequence[Path]) -> Generator[dict[Path, Path], None, None]:
    """Stage beside each destination. Publish in order, rolling back completed renames."""
    with ExitStack() as stack:
        staged: dict[Path, Path] = {}
        backups: dict[Path, Path] = {}
        for dest in outputs:
            dest.parent.mkdir(parents=True, exist_ok=True)
            directory = Path(
                stack.enter_context(TemporaryDirectory(prefix=".trtvideo-stage-", dir=dest.parent))
            )
            (directory / "new").mkdir()
            staged[dest] = directory / "new" / dest.name
        yield staged

        for dest, new in staged.items():
            if new.stat().st_size == 0:
                raise ValueError(f"Empty output artifact for {dest}")
            if dest.exists():
                backup = new.parent.parent / "previous"
                try:
                    os.link(dest, backup)
                except OSError:
                    shutil.copy2(dest, backup)
                new.chmod(dest.stat().st_mode)
                backups[dest] = backup

        published: list[Path] = []
        try:
            for dest, new in staged.items():
                os.replace(new, dest)
                published.append(dest)
        except OSError:
            for dest in reversed(published):
                if dest in backups:
                    os.replace(backups[dest], dest)
                else:
                    dest.unlink()
            raise
