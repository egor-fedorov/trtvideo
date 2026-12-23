"""Path mapping shared by live tuning and replay of a copied session."""

from pathlib import Path
from typing import Protocol

from benchmarks.scripts.contracts.manifest import artifact_path


class EvidencePaths(Protocol):
    def resolve(self, path: str) -> Path: ...

    def canonical(self, path: Path) -> str: ...


class RepositoryEvidence:
    """The live sweep stores artifact paths relative to its checkout."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def resolve(self, path: str) -> Path:
        return artifact_path(self.root, path, label="Tuning evidence")

    def canonical(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()
