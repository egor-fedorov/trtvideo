"""Atomic output-container publication."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path
from types import TracebackType
from typing import Literal

from trtvideo.video.metadata import EMPTY_TRACK_PROPERTIES, VideoTrackProperties
from trtvideo.video.output.preservation import (
    MediaPreservationError,
    preflight_output_container,
)


class AtomicOutputTransaction:
    """Preflight and atomically expose one completed output container."""

    def __init__(
        self,
        input_path: str,
        output_path: str,
        *,
        preserve_chapters: bool,
        track_properties: VideoTrackProperties = EMPTY_TRACK_PROPERTIES,
        codec: str = "h264",
        main10: bool = False,
        mp4_copy_candidate: bool = False,
    ) -> None:
        self._input_path = input_path
        self._output_path = output_path
        self._preserve_chapters = preserve_chapters
        self._track_properties = track_properties
        self._codec = codec
        self._main10 = main10
        self._mp4_copy_candidate = mp4_copy_candidate
        self._temporary_path: Path | None = None

    def __enter__(self) -> Path:
        preflight_output_container(
            self._input_path,
            self._output_path,
            preserve_chapters=self._preserve_chapters,
            track_properties=self._track_properties,
            codec=self._codec,
            main10=self._main10,
            mp4_copy_candidate=self._mp4_copy_candidate,
        )
        self._temporary_path = create_staging_output(self._output_path)
        return self._temporary_path

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        del exc_value, traceback
        temporary_path = self._temporary_path
        self._temporary_path = None
        if temporary_path is None:
            return False

        try:
            if exc_type is None:
                commit_atomic_output(temporary_path, self._output_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return False


def create_staging_output(output_path: str) -> Path:
    """Reserve a same-directory temporary path suitable for atomic replacement."""
    output = Path(output_path)
    parent = output.parent
    if not parent.is_dir():
        raise MediaPreservationError(f"output directory does not exist: {parent}")
    if not output.suffix:
        raise MediaPreservationError(
            "output path must have a container extension such as .mkv or .mp4"
        )

    fd, temporary = tempfile.mkstemp(
        prefix=f".{output.stem}.",
        suffix=f".partial{output.suffix}",
        dir=parent,
    )
    os.close(fd)
    return Path(temporary)


def commit_atomic_output(temporary_path: Path, output_path: str) -> None:
    """Atomically expose a completed output without leaving partial media behind."""
    dest = Path(output_path)
    try:
        existing = dest.lstat()
    except FileNotFoundError:
        existing = None
    if existing is not None and stat.S_ISREG(existing.st_mode):
        mode = existing.st_mode & 0o777
    else:
        # Ask the filesystem for normal creation permissions without changing the
        # process-wide umask or making unfinished media readable.
        with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
            probe = Path(directory, "mode")
            probe.touch()
            mode = stat.S_IMODE(probe.stat().st_mode)
    temporary_path.chmod(mode)
    os.replace(temporary_path, output_path)
