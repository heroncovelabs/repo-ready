"""Deterministic sliding time-window aggregation for SLO tracking.

``SlidingWindowSet`` keeps the events of one series (for example one service
route) ordered by timestamp and summarises them over the trailing 5m, 1h and
6h windows ending at a caller-supplied ``now``. A window of ``seconds`` covers
the half-open interval ``(now - seconds, now]``.

Each ``WindowStats`` carries request and error counts, the error rate, the
error-budget burn rate and exact nearest-rank p50/p95/p99 latencies. Empty
windows report zero rates and ``None`` percentiles instead of dividing by zero.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass

WINDOWS: tuple[tuple[str, int], ...] = (("5m", 300), ("1h", 3600), ("6h", 21600))
PERCENTILES: tuple[int, ...] = (50, 95, 99)


def nearest_rank(sorted_values: Sequence[float], percentile: int) -> float | None:
    """Return the nearest-rank percentile of already sorted values.

    The rank is ``ceil(percentile / 100 * n)``, computed with integers so the
    result is exact. Returns ``None`` for an empty sequence.
    """
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")
    if not sorted_values:
        return None
    rank = (percentile * len(sorted_values) + 99) // 100
    return sorted_values[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget is consumed (1.0 = exactly on budget).

    A window without traffic consumes no budget, so its burn rate is 0.0. The
    budget is rounded to 12 decimals so that, for example, 0.999 yields exactly
    0.001 and threshold comparisons are not skewed by float residue.
    """
    if total == 0:
        return 0.0
    budget = round(1.0 - slo_target, 12)
    return errors / (total * budget)


def validate_slo_target(slo_target: float) -> None:
    if not 0.0 < slo_target < 1.0:
        raise ValueError(f"slo_target must be strictly between 0 and 1, got {slo_target}")


@dataclass(frozen=True)
class Event:
    timestamp: float
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class WindowStats:
    window: str
    seconds: int
    total: int
    errors: int
    error_rate: float
    burn_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "window": self.window,
            "seconds": self.seconds,
            "total": self.total,
            "errors": self.errors,
            "error_rate": round(self.error_rate, 6),
            "burn_rate": round(self.burn_rate, 6),
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
        }


def _timestamp(event: Event) -> float:
    return event.timestamp


class SlidingWindowSet:
    """Timestamp-ordered events of one series, summarised per trailing window."""

    def __init__(
        self,
        slo_target: float = 0.999,
        windows: Sequence[tuple[str, int]] = WINDOWS,
    ) -> None:
        validate_slo_target(slo_target)
        if not windows:
            raise ValueError("at least one window is required")
        self.slo_target = slo_target
        self.windows = tuple(windows)
        self.retention_s = max(seconds for _, seconds in self.windows)
        self._events: list[Event] = []

    def __len__(self) -> int:
        return len(self._events)

    def add(self, event: Event) -> None:
        """Insert an event in timestamp order; ties keep arrival order."""
        bisect.insort_right(self._events, event, key=_timestamp)

    def evict(self, now: float) -> None:
        """Drop events that no window ending at ``now`` can contain."""
        cutoff = bisect.bisect_right(self._events, now - self.retention_s, key=_timestamp)
        del self._events[:cutoff]

    def stats(self, now: float) -> tuple[WindowStats, ...]:
        end = bisect.bisect_right(self._events, now, key=_timestamp)
        return tuple(self._window_stats(name, seconds, now, end) for name, seconds in self.windows)

    def _window_stats(self, name: str, seconds: int, now: float, end: int) -> WindowStats:
        start = bisect.bisect_right(self._events, now - seconds, key=_timestamp)
        events = self._events[start:end]
        total = len(events)
        errors = sum(1 for event in events if event.is_error)
        latencies = sorted(event.latency_ms for event in events)
        p50, p95, p99 = (nearest_rank(latencies, p) for p in PERCENTILES)
        return WindowStats(
            window=name,
            seconds=seconds,
            total=total,
            errors=errors,
            error_rate=errors / total if total else 0.0,
            burn_rate=burn_rate(errors, total, self.slo_target),
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
        )
