"""Bounded duration summaries for the frame loop and stage profiler."""

from dataclasses import dataclass, field


@dataclass(slots=True)
class DurationStats:
    count: int = 0
    total: float = 0.0
    minimum: float = 0.0
    maximum: float = 0.0

    def record(self, value: float) -> None:
        if not self.count or value < self.minimum:
            self.minimum = value
        if not self.count or value > self.maximum:
            self.maximum = value
        self.count += 1
        self.total += value

    @property
    def average(self) -> float:
        return self.total / self.count if self.count else 0.0


@dataclass(slots=True)
class FrameTimings:
    """Keep the entire clip as the fallback until a post-warmup frame arrives."""

    warmup_frames: int
    all_frames: DurationStats = field(default_factory=DurationStats, init=False)
    _post_warmup: DurationStats = field(default_factory=DurationStats, init=False)

    def record(self, duration: float) -> None:
        self.all_frames.record(duration)
        if self.warmup_frames and self.all_frames.count > self.warmup_frames:
            self._post_warmup.record(duration)

    @property
    def measured(self) -> DurationStats:
        return self._post_warmup if self._post_warmup.count else self.all_frames

    @property
    def excluded(self) -> int:
        return self.all_frames.count - self.measured.count
