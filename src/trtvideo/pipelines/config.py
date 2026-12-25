"""Typed configuration and errors for the production video pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from trtvideo.artifacts import validate_destinations
from trtvideo.video.hdr import HdrMode
from trtvideo.video.nvcodec.bitrate import MAX_NVENC_BITRATE_BPS


class PipelineError(RuntimeError):
    """Raised when the requested production pipeline cannot run."""


@dataclass(frozen=True, slots=True)
class ProcessConfig:
    """Validated input to the GPU-resident processing pipeline."""

    engine_path: Path
    input_path: Path
    output_path: Path
    gpu_id: int = 0
    max_frames: int = 0
    warmup_frames: int = 1
    log_interval: int = 10
    profile: bool = False
    profile_json_path: Path | None = None
    result_json_path: Path | None = None
    progress_jsonl_path: Path | None = None
    benchmark_lifecycle_path: Path | None = None
    bitrate_mbps: float | None = None
    codec: Literal["h264", "hevc"] = "h264"
    verbose: bool = False
    quiet: bool = False
    hdr_mode: HdrMode | None = None
    engine_manifest_path: Path | None = None
    cuda_wait: Literal["auto", "blocking"] = "auto"

    def __post_init__(self) -> None:
        if self.gpu_id < 0:
            raise PipelineError("--gpu-id must be non-negative")
        if self.cuda_wait not in ("auto", "blocking"):
            raise PipelineError("--cuda-wait must be auto or blocking")
        if self.max_frames < 0:
            raise PipelineError("--max-frames must be non-negative")
        if self.warmup_frames < 0:
            raise PipelineError("--warmup-frames must be non-negative")
        if self.log_interval <= 0:
            raise PipelineError("--log-interval must be greater than zero")
        # Conversion to whole bits per second truncates the fractional part.
        if self.bitrate_mbps is not None and not (
            1 <= self.bitrate_mbps * 1_000_000 < MAX_NVENC_BITRATE_BPS + 1
        ):
            raise PipelineError(
                f"--bitrate-mbps must specify a finite target of 1..{MAX_NVENC_BITRATE_BPS} bps"
            )
        self.validate_outputs()

    def validate_outputs(self) -> None:
        """Check all destinations together, including existing aliases on disk."""
        stdout = Path("-")
        if self.result_json_path == self.progress_jsonl_path == stdout:
            raise PipelineError(
                "--result-json and --progress-jsonl must use different destinations"
            )
        if stdout in (self.profile_json_path, self.benchmark_lifecycle_path):
            raise PipelineError("Only --result-json and --progress-jsonl support '-' for stdout")
        reports = (
            self.result_json_path,
            self.progress_jsonl_path,
            self.profile_json_path,
            self.benchmark_lifecycle_path,
        )
        outputs = [self.output_path] + [p for p in reports if p is not None and p != stdout]
        inputs = [self.input_path, self.engine_path, Path(f"{self.engine_path}.json")]
        if self.engine_manifest_path is not None:
            inputs.append(self.engine_manifest_path)
        try:
            validate_destinations(outputs, inputs)
        except (OSError, ValueError) as exc:
            raise PipelineError(
                f"Outputs must use different destinations and must not overwrite inputs: {exc}"
            ) from exc


def default_output_path(input_path: Path) -> Path:
    """Return the implicit output path used when --output is omitted."""
    return input_path.with_name(f"{input_path.stem}_processed{input_path.suffix}")
