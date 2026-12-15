#!/usr/bin/env python3
"""Run or resume a rotated campaign and persist its actual execution order."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.scripts.campaign.core import (
    CONFIG_NAME,
    EVENT_LOG_NAME,
    CampaignConfig,
    CampaignEvent,
    CampaignStep,
    append_event,
    campaign_steps,
    load_campaign_config,
    load_events,
    validate_event_prefix,
    write_campaign_config,
)
from benchmarks.scripts.contracts.numbers import is_finite_number

_UTC = timezone.utc  # noqa: UP017 - campaign orchestration supports host Python 3.10.


class CampaignRunError(RuntimeError):
    """Raised when campaign execution cannot preserve the benchmark contract."""


def _utc_now() -> datetime:
    return datetime.now(_UTC)


def _manifest_is_valid(path: Path) -> bool:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(value, dict) and value.get("status") == "valid"


def _verify_tracked_manifests(
    campaign_dir: Path,
    completed: list[CampaignEvent],
) -> None:
    tracked = {event.manifest for event in completed}
    for event in completed:
        path = campaign_dir / event.manifest
        if not _manifest_is_valid(path):
            raise CampaignRunError(f"Tracked campaign manifest is missing or invalid: {path}")

    discovered = {
        path.relative_to(campaign_dir).as_posix()
        for path in campaign_dir.glob("*/round-*/run-01/manifest.json")
    }
    untracked = sorted(discovered - tracked)
    if untracked:
        raise CampaignRunError(
            "Campaign contains manifests without completed execution events: "
            + ", ".join(untracked)
        )


RoundRunner = Callable[[str, int], int]


def _run_step(
    step: CampaignStep,
    *,
    attempt_index: int,
    previous: CampaignEvent | None,
    campaign_dir: Path,
    run_round: RoundRunner,
    idle_seconds: float,
) -> CampaignEvent:
    required_idle = 0.0 if previous is None else idle_seconds
    idle_started = time.monotonic_ns()
    if previous is not None:
        previous.check_next_wait(idle_started)
    if required_idle:
        time.sleep(required_idle)
    started_clock = time.monotonic_ns()
    started = _utc_now()
    code = run_round(step.implementation, step.round_index)
    finished_clock = time.monotonic_ns()
    finished = _utc_now()
    manifest_path = campaign_dir / step.manifest_path
    valid_manifest = _manifest_is_valid(manifest_path)
    completed = code == 0 and valid_manifest
    returncode = code if code != 0 else (0 if valid_manifest else 2)
    return CampaignEvent(
        schema_version=2,
        attempt_index=attempt_index,
        sequence_index=step.sequence_index,
        round_index=step.round_index,
        implementation=step.implementation,
        status="completed" if completed else "failed",
        returncode=returncode,
        required_idle_seconds=required_idle,
        observed_idle_seconds=(started_clock - idle_started) / 1e9,
        started_at_utc=started.isoformat(),
        finished_at_utc=finished.isoformat(),
        duration_seconds=(finished_clock - started_clock) / 1e9,
        manifest=step.manifest_path.as_posix(),
        idle_started_ns=idle_started,
        step_started_ns=started_clock,
        step_finished_ns=finished_clock,
    )


def _run_until(
    rounds: int,
    *,
    events_path: Path,
    campaign_dir: Path,
    run_round: RoundRunner,
    idle_seconds: float,
) -> list[CampaignEvent]:
    events = load_events(events_path)
    completed = validate_event_prefix(events, idle_seconds=idle_seconds)
    _verify_tracked_manifests(campaign_dir, completed)
    expected = campaign_steps(rounds)
    for step in expected[len(completed) :]:
        print(
            f"[campaign {step.sequence_index}/{len(expected)}] "
            f"{step.implementation}, round {step.round_index}/{rounds}",
            flush=True,
        )
        previous = completed[-1] if completed else None
        event = _run_step(
            step,
            attempt_index=len(events) + 1,
            previous=previous,
            campaign_dir=campaign_dir,
            run_round=run_round,
            idle_seconds=idle_seconds,
        )
        append_event(events_path, event)
        events.append(event)
        if event.status != "completed":
            raise CampaignRunError(
                f"{step.implementation} round {step.round_index} failed; "
                f"see {campaign_dir / step.manifest_path.parent}"
            )
        # Campaign-wide luma comparisons only use the measured video.
        (campaign_dir / step.manifest_path.with_name("warmup.mp4")).unlink(missing_ok=True)
        completed.append(event)
    return completed


def run_campaign(
    campaign_dir: Path,
    *,
    config: CampaignConfig,
    idle_seconds: float,
    resume: bool,
    run_round: RoundRunner,
    aggregate: Callable[[bool], int],
) -> int:
    if not is_finite_number(idle_seconds) or idle_seconds < 0:
        raise CampaignRunError("idle-seconds must be finite and non-negative")
    events_path = campaign_dir / EVENT_LOG_NAME
    config_path = campaign_dir / CONFIG_NAME
    if config_path.exists():
        if not resume:
            raise CampaignRunError(f"Campaign config already exists; use --resume: {config_path}")
        stored_config = load_campaign_config(config_path)
        if stored_config != config:
            raise CampaignRunError(
                "Campaign execution profile or runner arguments changed on resume"
            )
    else:
        if resume:
            raise CampaignRunError(f"Campaign config is missing; cannot resume: {config_path}")
        write_campaign_config(config_path, config)

    if not resume and events_path.exists():
        raise CampaignRunError(f"Campaign event log already exists; use --resume: {events_path}")

    def rounds(count: int) -> list[CampaignEvent]:
        return _run_until(
            count,
            events_path=events_path,
            campaign_dir=campaign_dir,
            run_round=run_round,
            idle_seconds=idle_seconds,
        )

    completed = rounds(3)
    if len(completed) <= len(campaign_steps(3)):
        status = aggregate(True)
        if status != 3:
            return status
    rounds(5)
    return aggregate(False)
