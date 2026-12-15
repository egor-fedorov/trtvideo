"""Decoded luma repeatability within one product, profile and frame window."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any, TypeGuard

from benchmarks.scripts.contracts.manifest import ManifestContractError


class LumaMismatch(ManifestContractError):
    """Two otherwise successful runs require a retained-output investigation."""

    def __init__(
        self,
        label: str,
        differences: list[int],
        reference: dict[str, Any],
        other: dict[str, Any],
        frames: int,
    ) -> None:
        super().__init__(
            f"{label}: decoded luma differs on {len(differences)}/{frames} frames; "
            f"first zero-based index {differences[0]}"
        )
        self.differences = differences
        self.frames = frames
        self.outputs = (reference["measured"].get("output"), other["measured"].get("output"))


def valid_fingerprints(values: object, frames: int) -> TypeGuard[list[str]]:
    return (
        isinstance(values, list)
        and len(values) == frames
        and all(isinstance(v, str) and re.fullmatch(r"[a-f0-9]{32}", v) for v in values)
    )


def verify_repeats(manifests: Sequence[dict[str, Any]], *, label: str) -> str:
    """Check all measured frames and return one compact sequence digest."""
    if not manifests:
        raise ManifestContractError(f"{label}: no measured runs")
    frames = manifests[0]["parameters"]["frames"]
    first: list[str] = []
    for index, manifest in enumerate(manifests, 1):
        observed = manifest["measured"]["validation"].get("observed", {})
        values = observed.get("luma_murmur3") if isinstance(observed, dict) else None
        if not valid_fingerprints(values, frames):
            raise ManifestContractError(
                f"{label} run {index}: missing or invalid luma fingerprints"
            )
        if index == 1:
            first = values
        elif first != values:
            differences = [i for i, (a, b) in enumerate(zip(first, values, strict=True)) if a != b]
            raise LumaMismatch(
                f"{label} run 1 vs {index}", differences, manifests[0], manifest, frames
            )
    return hashlib.sha256("".join(first).encode("ascii")).hexdigest()
