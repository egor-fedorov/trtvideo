"""Native TheAnimeScripter evidence, independent of how the JSON was obtained."""

from collections.abc import Mapping
from typing import Any

from benchmarks.scripts.contracts.benchmark import CompetitorError
from benchmarks.scripts.contracts.numbers import is_integer
from benchmarks.scripts.runners.tas_profile import TasExecutionProfile


def validate_runtime_evidence(
    evidence: dict[str, Any],
    *,
    profile: TasExecutionProfile,
    frames: int,
    engine_sha256: str,
    onnx_sha256: str,
    source_revision: str,
    adapter_sha256: str,
    runtime_versions: Mapping[str, str],
) -> dict[str, Any]:
    """Require actual I/O backends and reuse of the prebuilt canonical engine.

    Adapter schema v1 reports effective (not requested) decode_method/writer,
    cuda_graph, engine_reused, processed_frames, engine_sha256, onnx_sha256,
    source_revision, adapter_sha256 and a runtime version object. A valid
    document has status='valid' and an empty errors list.
    """
    if not isinstance(evidence, dict):
        raise CompetitorError("Missing TAS runtime evidence")
    if type(evidence.get("schema_version")) is not int or evidence["schema_version"] != 1:
        raise CompetitorError("Unsupported TAS runtime evidence schema")
    if evidence.get("status") != "valid" or evidence.get("errors") != []:
        raise CompetitorError(f"TAS runtime evidence is not valid: {evidence.get('errors')!r}")
    expected: dict[str, str | bool | int] = {
        "decode_method": profile.decode_method,
        "writer": profile.writer,
        "cuda_graph": True,
        "engine_reused": True,
        "processed_frames": frames,
        "engine_sha256": engine_sha256,
        "onnx_sha256": onnx_sha256,
        "source_revision": source_revision,
        "adapter_sha256": adapter_sha256,
    }
    mismatches = [
        key
        for key, value in expected.items()
        if type(evidence.get(key)) is not type(value) or evidence.get(key) != value
    ]
    if mismatches:
        raise CompetitorError(
            "TAS runtime evidence differs from the contract: " + ", ".join(mismatches)
        )
    runtime = evidence.get("runtime")
    if not isinstance(runtime, dict):
        raise CompetitorError("TAS runtime evidence has no runtime version object")
    for name in ("python", "torch", "tensorrt", "nelux", "ffmpeg"):
        version = runtime.get(name)
        if not isinstance(version, str) or version.strip().lower() in {"", "unknown"}:
            raise CompetitorError(f"TAS runtime evidence has no {name} version")
    for name, version in runtime_versions.items():
        if runtime.get(name) != version:
            raise CompetitorError(f"TAS runtime evidence {name} differs from the engine build")
    return evidence


def validate_recorded_tas(run: dict[str, Any]) -> None:
    """Compare both invocations against the requested profile and measured model."""
    params = run["parameters"]
    profile = TasExecutionProfile(
        params["execution_profile"], params["decode_method"], params["writer"]
    )
    measured = run["measured"]["validation"].get("runtime_evidence")
    if not isinstance(measured, dict):
        raise CompetitorError("Missing TAS runtime evidence")
    revision = run.get("implementation", {}).get("source_revision", measured.get("source_revision"))
    adapter = measured.get("adapter_sha256")
    versions = measured.get("runtime")
    if (
        not isinstance(revision, str)
        or not revision
        or not isinstance(adapter, str)
        or len(adapter) != 64
        or not isinstance(versions, dict)
    ):
        raise CompetitorError("Incomplete TAS runtime identity")
    if params.get("cuda_graph") is not True:
        raise CompetitorError("TAS requires cuda_graph=true")
    for stage, count in (("measured", "frames"), ("warmup", "warmup_frames")):
        if not is_integer(params[count]) or params[count] <= 0:
            raise CompetitorError(f"Invalid TAS {count}")
        validate_runtime_evidence(
            run[stage]["validation"].get("runtime_evidence"),
            profile=profile,
            frames=params[count],
            engine_sha256=run["assets"]["engine"]["sha256"],
            onnx_sha256=run["assets"]["onnx"]["sha256"],
            source_revision=revision,
            adapter_sha256=adapter,
            runtime_versions=versions,
        )
