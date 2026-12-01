"""Generate deterministic SVG figures from published benchmark JSON."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "rtx-3090"
IMPLEMENTATION_LABELS = {
    "trtvideo": "trtvideo",
    "vstrt": "vs-mlrt",
    "vsgan": "VSGAN",
    "tas": "TAS",
}
TAS_IO_ORDER = (("cpu", "ffmpeg"), ("cpu", "nelux"), ("nvdec", "ffmpeg"), ("nvdec", "nelux"))


class FigureDataError(RuntimeError):
    """Published benchmark data cannot support the requested figures."""


@dataclass(frozen=True)
class Theme:
    name: str
    background: str
    panel: str
    text: str
    muted_text: str
    grid: str
    project: str
    vstrt: str
    external_product: str

    def implementation_color(self, implementation: str) -> str:
        return {
            "trtvideo": self.project,
            "vstrt": self.vstrt,
            "vsgan": self.external_product,
            "tas": self.external_product,
        }[implementation]


THEMES = {
    "light": Theme(
        name="light",
        background="#F8FAFC",
        panel="#F8FAFC",
        text="#14213D",
        muted_text="#526177",
        grid="#CBD5E1",
        project="#0086A8",
        vstrt="#64748B",
        external_product="#A87952",
    ),
    "dark": Theme(
        name="dark",
        background="#0B1220",
        panel="#0B1220",
        text="#E5EEF8",
        muted_text="#A7B4C5",
        grid="#334155",
        project="#36C5E8",
        vstrt="#94A3B8",
        external_product="#C9A27E",
    ),
}


@dataclass(frozen=True)
class SweepPoint:
    implementation: str
    candidate_id: str
    streams: int
    fps: float
    winner: bool


@dataclass(frozen=True)
class ResourceLimit:
    implementation: str
    streams: int
    kind: str


@dataclass(frozen=True)
class TasGridPoint:
    candidate_id: str
    decode_method: str
    writer: str
    status: str
    fps: float | None
    winner: bool


@dataclass(frozen=True)
class ImplementationResult:
    implementation: str
    fps: float
    cpu_cores: float
    peak_vram_mib: float


@dataclass(frozen=True)
class CandidateResources:
    candidate_id: str
    implementation: str
    stage: str
    profile: dict[str, Any]
    status: str
    cpu_cores: float | None
    peak_vram_mib: float | None
    frames: int | None
    runs: int | None
    winner: bool


@dataclass(frozen=True)
class WorkloadPanel:
    workload_id: str
    workload: str
    variant: str
    sweep: tuple[SweepPoint, ...]
    resource_limits: tuple[ResourceLimit, ...]
    results: tuple[ImplementationResult, ...]
    tas_grid: tuple[TasGridPoint, ...] = ()
    stream_winner_label: str = ""
    candidate_resources: tuple[CandidateResources, ...] = ()

    @property
    def title(self) -> str:
        return f"{self.workload} | {self.variant} -> {self.output_label}"

    @property
    def output_label(self) -> str:
        return "1440p" if self.variant == "720p" else "4K"

    def result(self, implementation: str) -> ImplementationResult:
        for result in self.results:
            if result.implementation == implementation:
                return result
        raise FigureDataError(f"{self.workload_id}/{self.variant} lacks {implementation} results")

    def fastest_external(self) -> ImplementationResult:
        return max(
            (result for result in self.results if result.implementation != "trtvideo"),
            key=lambda result: result.fps,
        )


@dataclass(frozen=True)
class PublishedFigureData:
    revision: str
    gpu: str
    cpu: str
    power_limit_w: float
    panels: tuple[WorkloadPanel, ...]

    @property
    def hardware_label(self) -> str:
        return f"{self.gpu} | {self.cpu} | {self.power_limit_w:g} W board limit"


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FigureDataError(f"Cannot load published result {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise FigureDataError(f"Published result must be a JSON object: {path}")
    return value


def _require_publishable(document: dict[str, Any], path: Path) -> None:
    if document.get("status") != "valid" or document.get("publishable") is not True:
        raise FigureDataError(f"Published result is not valid and publishable: {path}")


def _workload_name(workload_id: str) -> str:
    if workload_id.startswith("realesrgan-"):
        return "RealESRGAN_x2plus"
    if workload_id.startswith("liveaction-span-"):
        return "SPAN"
    raise FigureDataError(f"Unknown published workload: {workload_id}")


def _result_from_json(value: dict[str, Any]) -> ImplementationResult:
    try:
        implementation = str(value["implementation"])
        return ImplementationResult(
            implementation=implementation,
            fps=float(value["fps_median"]),
            cpu_cores=float(value["cpu_cores"]),
            peak_vram_mib=float(value["peak_vram_mib"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise FigureDataError(f"Invalid final campaign result: {value}") from exc


def _sweep_from_json(
    selection: dict[str, Any],
) -> tuple[SweepPoint, ...]:
    winners = {
        str(value["candidate_id"])
        for value in selection.get("winners", {}).values()
        if isinstance(value, dict) and "candidate_id" in value
    }
    points: list[SweepPoint] = []
    candidates = selection.get("reconnaissance") or selection.get("candidates", [])
    for candidate in candidates:
        profile = candidate.get("execution_profile", {})
        implementation = str(candidate.get("implementation", ""))
        if implementation not in {"vstrt", "vsgan"}:
            continue
        if candidate.get("status") != "eligible":
            continue
        if profile.get("vapoursynth_threads") != "auto":
            continue
        if profile.get("cuda_graph") is not False:
            continue
        try:
            candidate_id = str(candidate["candidate_id"])
            points.append(
                SweepPoint(
                    implementation=implementation,
                    candidate_id=candidate_id,
                    streams=int(profile["num_streams"]),
                    fps=float(candidate["median_fps"]),
                    winner=candidate_id in winners,
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FigureDataError(f"Invalid tuned candidate: {candidate}") from exc
    return tuple(sorted(points, key=lambda point: (point.implementation, point.streams)))


def _resource_limits_from_json(selection: dict[str, Any]) -> tuple[ResourceLimit, ...]:
    limits = selection.get("search", {}).get("resource_limits", {})
    result = []
    for implementation in ("vstrt", "vsgan"):
        value = limits.get(implementation)
        if not isinstance(value, dict):
            continue
        try:
            result.append(
                ResourceLimit(
                    implementation=implementation,
                    streams=int(value["num_streams"]),
                    kind=str(value["kind"]),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FigureDataError(f"Invalid tuned resource limit: {value}") from exc
    return tuple(result)


def _stream_winner_label(selection: dict[str, Any]) -> str:
    winner = selection.get("winners", {}).get("vstrt") or {}
    profile = winner.get("execution_profile", {})
    if "num_streams" not in profile or "cuda_graph" not in profile:
        return ""
    graph = "on" if profile["cuda_graph"] else "off"
    return f"Selected: {profile['num_streams']} streams, graph {graph}"


def _tas_grid_from_json(selection: dict[str, Any]) -> tuple[TasGridPoint, ...]:
    winner = selection.get("winners", {}).get("tas") or {}
    points = []
    seen = set()
    candidates = list(selection.get("reconnaissance", []))
    limits = selection.get("search", {}).get("resource_limits", {}).get("tas") or []
    candidates.extend({**limit, "implementation": "tas", "status": "OOM"} for limit in limits)
    candidates.extend(
        {**entry, "implementation": "tas", "status": "quality failed"}
        for entry in selection.get("tas_preflight", {}).get("candidates", [])
        if entry.get("status") in {"invalid", "disqualified"}
    )
    for candidate in candidates:
        if candidate.get("implementation") != "tas":
            continue
        profile = candidate.get("execution_profile", {})
        key = (profile.get("decode_method"), profile.get("writer"))
        if key not in TAS_IO_ORDER or key in seen or profile.get("cuda_graph") is not True:
            raise FigureDataError(f"Invalid or duplicate TAS I/O profile: {profile}")
        seen.add(key)
        try:
            status = str(candidate["status"])
            points.append(
                TasGridPoint(
                    candidate_id=str(candidate["candidate_id"]),
                    decode_method=str(key[0]),
                    writer=str(key[1]),
                    status=status,
                    fps=float(candidate["median_fps"]) if status == "eligible" else None,
                    winner=candidate["candidate_id"] == winner.get("candidate_id"),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FigureDataError(f"Invalid TAS candidate: {candidate}") from exc
    return tuple(
        sorted(points, key=lambda point: TAS_IO_ORDER.index((point.decode_method, point.writer)))
    )


def _candidate_resources_from_json(selection: dict[str, Any]) -> tuple[CandidateResources, ...]:
    stages = (("reconnaissance", "reconnaissance"), ("candidates", "confirmation"))
    if not any(
        "resource_measurement" in item for key, _ in stages for item in selection.get(key, [])
    ):
        return ()  # Older publications did not export stage-bound resource evidence.
    points = []
    seen = set()
    for key, stage in stages:
        for item in selection.get(key, []):
            identity = (stage, item["candidate_id"])
            if identity in seen:
                raise FigureDataError(f"Duplicate candidate resource measurement: {identity}")
            seen.add(identity)
            cpu = vram = frames = runs = None
            if item["status"] == "eligible":
                measurement = item.get("resource_measurement", {})
                if (
                    measurement.get("stage") != stage
                    or measurement.get("vram_metric") != "peak_delta_mib"
                    or measurement.get("cpu_scope") != "measured-child-process-tree"
                    or measurement.get("cpu_accounting") != "getrusage(RUSAGE_CHILDREN)"
                ):
                    raise FigureDataError(
                        f"Candidate resource measurement contract changed: {identity}"
                    )
                cpu, vram = item.get("median_cpu_cores"), item.get("median_peak_vram_mib")
                if any(
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or value < 0
                    for value in (cpu, vram)
                ):
                    raise FigureDataError(
                        f"Candidate resource metrics are missing or invalid: {identity}"
                    )
                frames, runs = measurement.get("frames_per_run"), measurement.get("run_count")
                if any(type(value) is not int or value <= 0 for value in (frames, runs)):
                    raise FigureDataError(f"Candidate resource run counts are invalid: {identity}")
            winner = selection.get("winners", {}).get(item["implementation"]) or {}
            points.append(
                CandidateResources(
                    candidate_id=item["candidate_id"],
                    implementation=item["implementation"],
                    stage=stage,
                    profile=item["execution_profile"],
                    status=item["status"],
                    cpu_cores=cpu,
                    peak_vram_mib=vram,
                    frames=frames,
                    runs=runs,
                    winner=item["candidate_id"] == winner.get("candidate_id"),
                )
            )
    return tuple(points)


def load_published_data(results_dir: Path) -> PublishedFigureData:
    """Load and cross-check the self-contained published result classes."""
    tuned_path = results_dir / "tuned.json"
    tuned = _load_json(tuned_path)
    _require_publishable(tuned, tuned_path)

    tuned_revision = str(tuned.get("scope", {}).get("measurement_revision", ""))
    if not tuned_revision:
        raise FigureDataError("Published tuned results lack a measurement revision")

    try:
        hardware = tuned["environment"]["hardware"]
        gpu = str(hardware["gpu"]["name"])
        cpu = str(hardware["cpu"]["model"])
        power_limit_w = float(hardware["gpu"]["power_limit_w"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FigureDataError("Published tuned results lack hardware identity") from exc

    panels: list[WorkloadPanel] = []
    for workload in tuned.get("workloads", []):
        workload_id = str(workload.get("workload_id", ""))
        variant = str(workload.get("variant", ""))
        final_campaign = workload.get("final_campaign", {})
        if (
            workload.get("status") != "valid"
            or final_campaign.get("status") != "valid"
            or final_campaign.get("publishable") is not True
        ):
            raise FigureDataError(f"Tuned workload is not publishable: {workload_id}/{variant}")
        results = tuple(_result_from_json(result) for result in final_campaign.get("results", []))
        implementations = {result.implementation for result in results}
        if (
            "trtvideo" not in implementations
            or len(implementations) < 2
            or len(implementations) != len(results)
            or not implementations <= IMPLEMENTATION_LABELS.keys()
        ):
            raise FigureDataError(
                f"Unexpected implementations for {workload_id}/{variant}: {sorted(implementations)}"
            )
        panels.append(
            WorkloadPanel(
                workload_id=workload_id,
                workload=_workload_name(workload_id),
                variant=variant,
                sweep=_sweep_from_json(workload.get("selection", {})),
                resource_limits=_resource_limits_from_json(workload.get("selection", {})),
                results=results,
                tas_grid=_tas_grid_from_json(workload.get("selection", {})),
                stream_winner_label=_stream_winner_label(workload.get("selection", {})),
                candidate_resources=_candidate_resources_from_json(workload.get("selection", {})),
            )
        )

    expected_keys = {
        ("RealESRGAN_x2plus", "720p"),
        ("RealESRGAN_x2plus", "1080p"),
        ("SPAN", "720p"),
        ("SPAN", "1080p"),
    }
    actual_keys = {(panel.workload, panel.variant) for panel in panels}
    if actual_keys != expected_keys:
        raise FigureDataError(f"Published tuned matrix is incomplete: {sorted(actual_keys)}")
    panels.sort(
        key=lambda panel: (
            0 if panel.workload == "RealESRGAN_x2plus" else 1,
            0 if panel.variant == "720p" else 1,
        )
    )
    return PublishedFigureData(
        revision=tuned_revision,
        gpu=gpu,
        cpu=cpu,
        power_limit_w=power_limit_w,
        panels=tuple(panels),
    )


def _configure_matplotlib(theme: Theme) -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelcolor": theme.muted_text,
            "axes.edgecolor": theme.grid,
            "axes.facecolor": theme.panel,
            "figure.facecolor": theme.background,
            "savefig.facecolor": theme.background,
            "svg.fonttype": "none",
            "svg.hashsalt": "trtvideo-benchmark-figures-v1",
            "text.color": theme.text,
            "xtick.color": theme.muted_text,
            "ytick.color": theme.muted_text,
        }
    )


def _style_panel(ax: Axes, theme: Theme, *, horizontal_grid: bool = True) -> None:
    ax.set_facecolor(theme.panel)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    if horizontal_grid:
        ax.grid(axis="y", color=theme.grid, linewidth=0.8, alpha=0.6)
    ax.set_axisbelow(True)


def _panel_heading(ax: Axes, panel: WorkloadPanel, theme: Theme) -> None:
    ax.text(
        0.0,
        1.04,
        panel.title,
        transform=ax.transAxes,
        color=theme.text,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _hardware_footer(figure: Figure, data: PublishedFigureData, theme: Theme) -> None:
    figure.text(
        0.99,
        0.015,
        data.hardware_label,
        color=theme.muted_text,
        fontsize=7.5,
        ha="right",
        va="bottom",
    )


def _save_figure(figure: Figure, path: Path, theme: Theme) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        path,
        format="svg",
        facecolor=theme.background,
        bbox_inches="tight",
        metadata={
            "Creator": "trtvideo benchmark figure generator",
            "Date": None,
        },
    )
    plt.close(figure)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(
        "\n".join(line.rstrip() for line in lines) + "\n",
        encoding="utf-8",
    )


def _stream_series(points: Iterable[tuple[int, float]]) -> tuple[list[int], list[float]]:
    """Keep isolated measurements as markers; NaN breaks the line across a gap."""
    xs: list[int] = []
    ys: list[float] = []
    for count, value in sorted(points):
        if xs and count > xs[-1] + 1:
            xs.append(xs[-1] + 1)
            ys.append(math.nan)
        xs.append(count)
        ys.append(value)
    return xs, ys


def render_tuned_sweep(
    data: PublishedFigureData,
    output_path: Path,
    theme: Theme,
) -> None:
    """Use categorical I/O panels for TAS; preserve historical stream figures."""
    if any(result.implementation == "tas" for panel in data.panels for result in panel.results):
        _render_tas_tuned_sweep(data, output_path, theme)
        return
    _configure_matplotlib(theme)
    figure, axes = plt.subplots(2, 2, figsize=(11.6, 7.2))
    for ax, panel in zip(axes.flat, data.panels, strict=True):
        _style_panel(ax, theme)
        observed_fps: list[float] = []
        for implementation in ("vstrt", "vsgan"):
            if not any(result.implementation == implementation for result in panel.results):
                continue
            points = [point for point in panel.sweep if point.implementation == implementation]
            observed_fps.extend(point.fps for point in points)
            color = theme.implementation_color(implementation)
            ax.plot(
                *_stream_series((p.streams, p.fps) for p in points),
                color=color,
                linewidth=2.0,
                marker="o",
                markersize=4.5,
            )
            for point in points:
                if point.winner:
                    ax.scatter(
                        [point.streams],
                        [point.fps],
                        s=90,
                        facecolors="none",
                        edgecolors=color,
                        linewidths=1.5,
                        zorder=4,
                    )

        project_fps = panel.result("trtvideo").fps
        observed_fps.append(project_fps)
        ax.axhline(
            project_fps,
            color=theme.project,
            linewidth=1.7,
            linestyle=(0, (5, 3)),
        )

        maximum = max(observed_fps)
        lower = 0.0
        upper = maximum * 1.15
        maximum_streams = max(
            [point.streams for point in panel.sweep]
            + [limit.streams for limit in panel.resource_limits]
        )

        if panel.resource_limits:
            limit_streams = sorted({limit.streams for limit in panel.resource_limits})
            for limit_stream in limit_streams:
                implementations = [
                    IMPLEMENTATION_LABELS[limit.implementation]
                    for limit in panel.resource_limits
                    if limit.streams == limit_stream
                ]
                ax.scatter(
                    [limit_stream],
                    [upper * 0.045],
                    marker="x",
                    s=42,
                    color=theme.text,
                    linewidths=1.4,
                    zorder=5,
                )
                ax.text(
                    limit_stream,
                    upper * 0.075,
                    f"{' / '.join(implementations)} OOM",
                    color=theme.text,
                    fontsize=7.5,
                    ha="center",
                    va="bottom",
                )

        ax.set_xlim(0.8, maximum_streams + 0.2)
        ax.set_ylim(lower, upper)
        ax.set_xticks(range(1, maximum_streams + 1))
        ax.tick_params(axis="both", colors=theme.text)
        ax.set_xlabel("TensorRT streams", color=theme.text)
        ax.set_ylabel("End-to-end FPS", color=theme.text)
        _panel_heading(ax, panel, theme)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=theme.project,
            linewidth=1.7,
            linestyle=(0, (5, 3)),
            label=IMPLEMENTATION_LABELS["trtvideo"],
        ),
        Line2D(
            [0],
            [0],
            color=theme.vstrt,
            linewidth=2.0,
            marker="o",
            markersize=4.5,
            label=IMPLEMENTATION_LABELS["vstrt"],
        ),
        Line2D(
            [0],
            [0],
            color=theme.external_product,
            linewidth=2.0,
            marker="o",
            markersize=4.5,
            label=IMPLEMENTATION_LABELS["vsgan"],
        ),
    ]
    figure.legend(
        handles=[
            handle
            for handle in legend_handles
            if handle.get_label()
            in {
                IMPLEMENTATION_LABELS[result.implementation]
                for panel in data.panels
                for result in panel.results
            }
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
        labelcolor=theme.text,
        bbox_to_anchor=(0.5, 0.995),
    )
    _hardware_footer(figure, data, theme)
    figure.subplots_adjust(left=0.08, right=0.97, top=0.89, bottom=0.12, hspace=0.42)
    _save_figure(figure, output_path, theme)


def _render_tas_tuned_sweep(
    data: PublishedFigureData,
    output_path: Path,
    theme: Theme,
) -> None:
    _configure_matplotlib(theme)
    figure, axes = plt.subplots(len(data.panels), 2, figsize=(11.6, 12.0), squeeze=False)
    for (stream_ax, grid_ax), panel in zip(axes, data.panels, strict=True):
        project_fps = panel.result("trtvideo").fps
        points = [point for point in panel.sweep if point.implementation == "vstrt"]
        upper = (
            max(
                [project_fps]
                + [p.fps for p in points]
                + [p.fps for p in panel.tas_grid if p.fps is not None]
            )
            * 1.15
        )
        for ax in (stream_ax, grid_ax):
            _style_panel(ax, theme)
            ax.set_ylim(0, upper)
            ax.axhline(project_fps, color=theme.project, linewidth=1.7, linestyle=(0, (5, 3)))
            ax.set_ylabel("End-to-end FPS", color=theme.text)
            ax.tick_params(axis="both", colors=theme.text)
        _panel_heading(stream_ax, panel, theme)
        stream_ax.text(
            0.02,
            0.05,
            panel.stream_winner_label,
            transform=stream_ax.transAxes,
            color=theme.text,
            fontsize=8,
            va="bottom",
        )
        stream_ax.plot(
            *_stream_series((p.streams, p.fps) for p in points),
            color=theme.vstrt,
            marker="o",
            linewidth=2,
        )
        for point in points:
            if point.winner:
                stream_ax.scatter(
                    [point.streams],
                    [point.fps],
                    s=90,
                    facecolors="none",
                    edgecolors=theme.vstrt,
                    zorder=4,
                )
        limits = [limit for limit in panel.resource_limits if limit.implementation == "vstrt"]
        maximum_streams = max(
            [p.streams for p in points] + [limit.streams for limit in limits] + [1]
        )
        stream_ax.set_xticks(range(1, maximum_streams + 1))
        stream_ax.set_xlim(0.8, maximum_streams + 0.2)
        stream_ax.set_xlabel("vs-mlrt TensorRT streams (CUDA Graph off)", color=theme.text)
        for limit in limits:
            stream_ax.text(limit.streams, upper * 0.04, "OOM", color=theme.text, ha="center")
        by_io = {(point.decode_method, point.writer): point for point in panel.tas_grid}
        for position, key in enumerate(TAS_IO_ORDER):
            grid_point = by_io.get(key)
            if grid_point is not None and grid_point.fps is not None:
                grid_ax.bar(
                    position,
                    grid_point.fps,
                    width=0.6,
                    color=theme.implementation_color("tas"),
                    edgecolor=theme.text if grid_point.winner else "none",
                    linewidth=1.5,
                )
                # Short bars have no room for an inset label above the baseline.
                short = grid_point.fps < upper * 0.18
                grid_ax.text(
                    position,
                    grid_point.fps + upper * (0.025 if short else -0.055),
                    f"{grid_point.fps:.3f}",
                    color=theme.text,
                    fontsize=8,
                    ha="center",
                    va="bottom" if short else "top",
                    bbox={"facecolor": theme.panel, "edgecolor": "none", "pad": 1.5},
                )
            else:
                label = (
                    "not measured" if grid_point is None else grid_point.status.replace("-", " ")
                )
                grid_ax.text(
                    position,
                    upper * 0.04,
                    label,
                    color=theme.text,
                    fontsize=7,
                    ha="center",
                    rotation=25,
                )
        grid_ax.set_xticks(
            range(len(TAS_IO_ORDER)),
            [f"{decode.upper()}\n{writer}" for decode, writer in TAS_IO_ORDER],
        )
        grid_ax.set_xlabel("TAS decoder / writer (CUDA Graph on)", color=theme.text)
    figure.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=theme.project,
                linestyle=(0, (5, 3)),
                label="trtvideo final campaign",
            ),
            Line2D([0], [0], color=theme.vstrt, marker="o", label="vs-mlrt reconnaissance"),
            plt.Rectangle(
                (0, 0), 1, 1, color=theme.implementation_color("tas"), label="TAS reconnaissance"
            ),
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
        labelcolor=theme.text,
    )
    figure.text(
        0.5,
        0.04,
        "Search measurements, not final comparisons. "
        "Outlined marks identify selected configurations.",
        ha="center",
        color=theme.text,
        fontsize=8,
    )
    _hardware_footer(figure, data, theme)
    figure.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.10, hspace=0.85, wspace=0.24)
    _save_figure(figure, output_path, theme)


def render_throughput_resources(
    data: PublishedFigureData,
    output_path: Path,
    theme: Theme,
) -> None:
    """Compare project throughput and resource use with the fastest external result."""
    _configure_matplotlib(theme)
    figure, axes = plt.subplots(1, 3, figsize=(15.8, 5.6))
    y_positions = list(reversed(range(len(data.panels))))
    labels = [f"{panel.workload}\n{panel.variant} -> {panel.output_label}" for panel in data.panels]
    project_results = [panel.result("trtvideo") for panel in data.panels]
    external_results = [panel.fastest_external() for panel in data.panels]

    # Normalize per workload so slow models remain visible without truncating an FPS axis.
    metric_specs = (
        (
            "End-to-end throughput",
            [
                project.fps / external.fps
                for project, external in zip(project_results, external_results, strict=True)
            ],
            [1.0] * len(data.panels),
        ),
        (
            "Attributed CPU cores",
            [result.cpu_cores for result in project_results],
            [result.cpu_cores for result in external_results],
        ),
        (
            "Peak VRAM (GiB)",
            [result.peak_vram_mib / 1024.0 for result in project_results],
            [result.peak_vram_mib / 1024.0 for result in external_results],
        ),
    )
    bar_offset = 0.17
    bar_height = 0.3

    for axis_index, (ax, (title, project_values, external_values)) in enumerate(
        zip(axes, metric_specs, strict=True)
    ):
        _style_panel(ax, theme, horizontal_grid=False)
        ax.grid(axis="x", color=theme.grid, linewidth=0.8, alpha=0.6)
        maximum = max(project_values + external_values)

        ax.barh(
            [position + bar_offset for position in y_positions],
            project_values,
            height=bar_height,
            color=theme.project,
            edgecolor="none",
        )
        ax.barh(
            [position - bar_offset for position in y_positions],
            external_values,
            height=bar_height,
            color=theme.vstrt,
            edgecolor="none",
        )

        for index, (position, project_value, external_value) in enumerate(
            zip(y_positions, project_values, external_values, strict=True)
        ):
            external = external_results[index]
            if axis_index == 0:
                project = project_results[index]
                fps_delta = (project.fps / external.fps - 1.0) * 100.0
                ax.text(
                    project_value - 0.025,
                    position + bar_offset,
                    f"{project.fps:.3f} FPS",
                    color=theme.background,
                    fontsize=8,
                    fontweight="bold",
                    ha="right",
                    va="center",
                )
                ax.text(
                    project_value + 0.018,
                    position + bar_offset,
                    f"{fps_delta:+.1f}%",
                    color=theme.project,
                    fontsize=8,
                    fontweight="bold",
                    va="center",
                )
                ax.text(
                    external_value - 0.025,
                    position - bar_offset,
                    f"{external.fps:.3f} FPS",
                    color=theme.background,
                    fontsize=8,
                    fontweight="bold",
                    ha="right",
                    va="center",
                )
                ax.text(
                    external_value + 0.018,
                    position - bar_offset,
                    IMPLEMENTATION_LABELS[external.implementation],
                    color=theme.text,
                    fontsize=8,
                    va="center",
                )
            else:
                project_label = (
                    f"{project_value:.2f}" if axis_index == 1 else f"{project_value:.1f}"
                )
                external_label = (
                    f"{external_value:.2f}" if axis_index == 1 else f"{external_value:.1f}"
                )
                ax.text(
                    project_value + maximum * 0.018,
                    position + bar_offset,
                    project_label,
                    color=theme.project,
                    fontsize=8,
                    va="center",
                )
                ax.text(
                    external_value + maximum * 0.018,
                    position - bar_offset,
                    f"{external_label} {IMPLEMENTATION_LABELS[external.implementation]}",
                    color=theme.text,
                    fontsize=8,
                    va="center",
                )

        if axis_index == 0:
            ax.set_xlim(0, max(1.45, maximum * 1.15))
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            ax.axvline(1.0, color=theme.grid, linewidth=1.0, linestyle=(0, (3, 3)))
        else:
            ax.set_xlim(0, maximum * 1.28)
        ax.set_yticks(y_positions)
        if axis_index == 0:
            ax.set_yticklabels(labels)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_title(title, color=theme.text, fontsize=11, fontweight="bold", loc="left")
        ax.tick_params(axis="both", colors=theme.text)

    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in (theme.project, theme.vstrt)]
    figure.legend(
        handles,
        ("trtvideo", "fastest external"),
        loc="lower center",
        ncol=2,
        frameon=False,
        labelcolor=theme.text,
        bbox_to_anchor=(0.5, 0.035),
    )
    _hardware_footer(figure, data, theme)
    figure.subplots_adjust(left=0.16, right=0.99, top=0.9, bottom=0.16, wspace=0.24)
    _save_figure(figure, output_path, theme)


def render_tuning_resources(
    data: PublishedFigureData, output_path: Path, theme: Theme, *, stage: str
) -> None:
    """Keep stages and implementation-specific configuration axes separate."""
    _configure_matplotlib(theme)
    rows = [(panel, name) for panel in data.panels for name in ("vstrt", "tas")]
    figure, axes = plt.subplots(len(rows), 2, figsize=(11.6, 18.0), squeeze=False)
    for row_axes, (panel, implementation) in zip(axes, rows, strict=True):
        points = [
            point
            for point in panel.candidate_resources
            if point.stage == stage and point.implementation == implementation
        ]
        measured = [point for point in points if point.status == "eligible"]
        sizes = sorted({point.frames for point in measured if point.frames is not None})
        counts = sorted({point.runs for point in measured if point.runs is not None})
        repeats = f"{'/'.join(map(str, counts))} {'run' if counts == [1] else 'runs'}"
        detail = (
            f"{sizes[0]} frames/run; {repeats}" if len(sizes) == 1 else "no comparable measurements"
        )
        row_axes[0].text(
            0,
            1.25,
            f"{panel.title} | {IMPLEMENTATION_LABELS[implementation]} | {detail}",
            transform=row_axes[0].transAxes,
            color=theme.text,
            fontsize=10,
            fontweight="bold",
        )
        for ax, metric, divisor, title in zip(
            row_axes,
            ("cpu_cores", "peak_vram_mib"),
            (1, 1024),
            ("Attributed CPU cores", "Peak VRAM above baseline (GiB)"),
            strict=True,
        ):
            _style_panel(ax, theme)
            # Both implementations share a scale within each workload and stage.
            values = [
                getattr(point, metric) / divisor
                for point in panel.candidate_resources
                if point.stage == stage and point.status == "eligible"
            ]
            upper = max(values + [0.1]) * 1.25
            ax.set_ylim(0, upper)
            ax.set_title(title, loc="left", fontsize=9, color=theme.text)
            ax.tick_params(axis="both", colors=theme.text)
            color = theme.implementation_color(implementation)
            if implementation == "vstrt":
                limits = [
                    limit.streams
                    for limit in panel.resource_limits
                    if stage == "reconnaissance" and limit.implementation == implementation
                ]
                maximum = max([int(p.profile["num_streams"]) for p in points] + limits + [1])
                ax.set_xlim(0.8, maximum + 0.2)
                ax.set_xticks(range(1, maximum + 1))
                ax.set_xlabel("TensorRT streams", color=theme.text)
                for graph in (False, True):
                    ax.plot(
                        *_stream_series(
                            (p.profile["num_streams"], getattr(p, metric) / divisor)
                            for p in measured
                            if p.profile["cuda_graph"] is graph
                        ),
                        color=color,
                        marker="D" if graph else "o",
                        linestyle="none" if graph else "-",
                        markersize=8 if graph else 5,
                        markerfacecolor="none" if graph else color,
                        markeredgewidth=1.4,
                    )
                for point in measured:
                    if point.winner:
                        ax.scatter(
                            [point.profile["num_streams"]],
                            [getattr(point, metric) / divisor],
                            s=180,
                            facecolors="none",
                            edgecolors=theme.text,
                            linewidths=1.5,
                            zorder=5,
                        )
                for point in points:
                    if point.status != "eligible":
                        ax.text(
                            point.profile["num_streams"],
                            upper * 0.04,
                            "excluded",
                            color=theme.text,
                            ha="center",
                            fontsize=7,
                        )
                for limit in limits:
                    ax.text(limit, upper * 0.04, "OOM", color=theme.text, ha="center", fontsize=8)
            else:
                by_io = {(p.profile["decode_method"], p.profile["writer"]): p for p in points}
                for position, key in enumerate(TAS_IO_ORDER):
                    grid_point = by_io.get(key)
                    if grid_point is None or grid_point.status != "eligible":
                        label = "not measured" if grid_point is None else grid_point.status
                        if stage == "reconnaissance":
                            exclusion = next(
                                (
                                    p
                                    for p in panel.tas_grid
                                    if (p.decode_method, p.writer) == key and p.fps is None
                                ),
                                None,
                            )
                            if exclusion is not None:
                                label = exclusion.status
                        ax.text(
                            position, upper * 0.04, label, color=theme.text, ha="center", fontsize=7
                        )
                        continue
                    value = getattr(grid_point, metric) / divisor
                    ax.bar(
                        position,
                        value,
                        width=0.6,
                        color=color,
                        edgecolor=theme.text if grid_point.winner else "none",
                        linewidth=1.5,
                    )
                    ax.text(
                        position,
                        value + upper * 0.025,
                        f"{value:.2f}",
                        color=theme.text,
                        fontsize=8,
                        ha="center",
                    )
                ax.set_xticks(
                    range(4), [f"{decode.upper()}\n{writer}" for decode, writer in TAS_IO_ORDER]
                )
                ax.set_xlim(-0.5, 3.5)
                ax.set_xlabel("TAS decoder / writer (CUDA Graph on)", color=theme.text)
    figure.suptitle(f"Tuning resources | {stage.title()}", color=theme.text, fontsize=14, y=0.993)
    figure.legend(
        handles=[
            Line2D([0], [0], color=theme.vstrt, marker="o", label="vs-mlrt graph off"),
            Line2D(
                [0],
                [0],
                color=theme.vstrt,
                marker="D",
                markerfacecolor="none",
                linestyle="none",
                markersize=8,
                label="vs-mlrt graph on",
            ),
            plt.Rectangle((0, 0), 1, 1, color=theme.external_product, label="TAS graph on"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.978),
        ncol=3,
        frameon=False,
        labelcolor=theme.text,
    )
    figure.text(
        0.5,
        0.035,
        "Same-stage run medians; VRAM is peak increase over baseline. "
        "Outlines mark selected profiles.",
        ha="center",
        color=theme.text,
        fontsize=8,
    )
    _hardware_footer(figure, data, theme)
    figure.subplots_adjust(
        left=0.075, right=0.975, top=0.94, bottom=0.085, hspace=1.12, wspace=0.22
    )
    _save_figure(figure, output_path, theme)


def generate_figures(results_dir: Path, output_dir: Path) -> tuple[Path, ...]:
    """Generate every committed benchmark figure from published JSON."""
    data = load_published_data(results_dir)
    generated: list[Path] = []
    renderers = {
        "tuned-sweep": render_tuned_sweep,
        "throughput-resources": render_throughput_resources,
    }
    for stem, renderer in renderers.items():
        for theme in THEMES.values():
            path = output_dir / f"{stem}-{theme.name}.svg"
            renderer(data, path, theme)
            generated.append(path)
    if any(panel.candidate_resources for panel in data.panels):
        for stage in ("reconnaissance", "confirmation"):
            for theme in THEMES.values():
                path = output_dir / f"tuning-resources-{stage}-{theme.name}.svg"
                render_tuning_resources(data, path, theme, stage=stage)
                generated.append(path)
    return tuple(generated)


def check_figures(results_dir: Path, output_dir: Path) -> list[str]:
    """Return missing or stale committed figures without modifying them."""
    with tempfile.TemporaryDirectory(prefix="trtvideo-figures-") as temporary:
        generated_dir = Path(temporary)
        generated = generate_figures(results_dir, generated_dir)
        errors: list[str] = []
        expected_names = {path.name for path in generated}
        committed_names = {path.name for path in output_dir.glob("*.svg")}
        for filename in sorted(committed_names - expected_names):
            errors.append(f"unexpected: {output_dir / filename}")
        for filename in sorted(expected_names):
            expected = output_dir / filename
            actual = generated_dir / filename
            if not expected.exists():
                errors.append(f"missing: {expected}")
            elif expected.read_bytes() != actual.read_bytes():
                errors.append(f"stale: {expected}")
        return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing the published tuned.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="SVG output directory (default: RESULTS_DIR/figures)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail when committed SVG files differ; do not modify them",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results_dir = args.results_dir.resolve()
    output_dir = (
        args.output_dir.resolve() if args.output_dir is not None else results_dir / "figures"
    )
    if args.check:
        errors = check_figures(results_dir, output_dir)
        if errors:
            for error in errors:
                print(f"ERROR: benchmark figure {error}")
            raise SystemExit(2)
        print(f"Benchmark figures are current: {output_dir}")
        return

    generated = generate_figures(results_dir, output_dir)
    for path in generated:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
