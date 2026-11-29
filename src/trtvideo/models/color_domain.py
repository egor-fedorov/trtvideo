"""Author-declared input/output color domains, bound to serialized engine bytes."""

import hashlib
import json
from pathlib import Path

COLOR_DOMAINS = ("sdr", "bt2020-pq", "bt2020-hlg")


def require_model_domain(engine: Path, domain: str, manifest: Path | None = None) -> None:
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
    if "model_color_domains" in value:
        domains = value["model_color_domains"]
        if not isinstance(domains, list) or not domains or any(d not in COLOR_DOMAINS for d in domains):
            raise ValueError(f"Invalid model_color_domains in {sidecar}")
        with engine.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != value.get("engine_sha256"):
                raise ValueError(f"Engine SHA-256 does not match color declaration: {sidecar}")
    else:
        domains = ["sdr"]
    if domain not in domains:
        raise ValueError(
            f"Model declares {domains}, not {domain}. Use a model built for {domain}; "
            "use --hdr-mode tonemap with an SDR model."
        )
