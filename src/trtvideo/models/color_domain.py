"""Author-declared input/output color domains, bound to serialized engine bytes."""

import json
import re
from pathlib import Path

COLOR_DOMAINS = ("sdr", "bt2020-pq", "bt2020-hlg")


def rgb_processing_versions(*, declared_domains: bool) -> tuple[str, str]:
    if declared_domains:
        return "declared_rgb_0_1", "declared_rgb_0_1"
    return "uint8_to_float_0_1", "float_0_1_to_uint8"


def parse_model_color_domains(domains: object) -> list[str]:
    if not isinstance(domains, list) or not domains or any(d not in COLOR_DOMAINS for d in domains):
        raise ValueError("Invalid model_color_domains")
    return domains


def require_model_domain(engine: Path, domain: str, manifest: Path | None = None) -> str | None:
    """Check the requested domain and return the digest to enforce at deserialization."""
    sidecar = manifest or Path(f"{engine}.json")
    if not sidecar.exists() and manifest is None:
        value = {}
    else:
        try:
            value = json.loads(sidecar.read_bytes())
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read engine color declaration: {sidecar}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Invalid engine manifest: {sidecar}")
    digest = None
    if "model_color_domains" in value:
        try:
            domains = parse_model_color_domains(value["model_color_domains"])
        except ValueError as exc:
            raise ValueError(f"{exc} in {sidecar}") from exc
        digest = value.get("engine_sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"Invalid engine SHA-256 in color declaration: {sidecar}")
    else:
        domains = ["sdr"]
    if domain not in domains:
        raise ValueError(
            f"Model declares {domains}, not {domain}. Use a model built for {domain}; "
            "use --hdr-mode tonemap with an SDR model."
        )
    return digest
