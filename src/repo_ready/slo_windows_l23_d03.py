"""Deterministic sliding time-window aggregation for SLO tracking.

``SlidingWindowAggregator`` keeps the events of one service/route sorted by
timestamp and reports, for each configured window (5m, 1h and 6h by default),
the request and error counts, exact nearest-rank p50/p95/p99 latencies and the
error-budget burn rate.

A window ending at ``now`` with duration ``d`` covers the half-open interval
``(now - d, now]``. Events may be added out of order; they are inserted at
their sorted position so results never depend on arrival order.

Burn rate is the observed error rate divided by the error budget
(``1 - slo_target``). It is computed with exact rational arithmetic so that
threshold comparisons are not disturbed by binary floating-point noise, and an
empty window has a burn rate of ``0.0`` rather than raising.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

WINDOWS: tuple[tuple[str, float], ...] = (
    ("5m", 300.0),
    ("1h", 3600.0),
    ("6h", 21600.0),
)


@dataclass(frozen=True, order=True)
class Event:
    timestamp: float
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class WindowStats:
    window: str
    duration_s: float
    count: int
    errors: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    error_rate: float
    burn_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "window": self.window,
            "duration_s": self.duration_s,
            "count": self.count,
            "errors": self.errors,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "error_rate": self.error_rate,
            "burn_rate": self.burn_rate,
        }


def nearest_rank(sorted_values: Sequence[float], percentile: float) -> float | None:
    """Return the nearest-rank percentile of ascending values, or None if empty."""
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")
    if not sorted_values:
        return None
    rank = max(1, math.ceil(percentile * len(sorted_values) / 100))
    return sorted_values[rank - 1]


def error_rate(errors: int, total: int) -> float:
    """Return ``errors / total``, or ``0.0`` when there was no traffic."""
    if total == 0:
        return 0.0
    return float(Fraction(errors, total))


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget is consumed; 1.0 means exactly on budget."""
    budget = 1 - Fraction(str(slo_target))
    if not 0 < budget < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")
    if total == 0:
        return 0.0
    return float(Fraction(errors, total) / budget)


def _timestamp(event: Event) -> float:
    return event.timestamp


class SlidingWindowAggregator:
    """Timestamp-ordered event store answering multi-window SLO queries."""

    def __init__(
        self, slo_target: float, windows: Iterable[tuple[str, float]] = WINDOWS
    ) -> None:
        self.windows = tuple(windows)
        if not self.windows:
            raise ValueError("at least one window is required")
        if any(duration <= 0 for _, duration in self.windows):
            raise ValueError("window durations must be positive")
        burn_rate(0, 1, slo_target)  # validates the target
        self.slo_target = slo_target
        self._events: list[Event] = []

    @property
    def horizon_s(self) -> float:
        """Duration of the longest window."""
        return max(duration for _, duration in self.windows)

    def __len__(self) -> int:
        return len(self._events)

    def add(self, event: Event) -> None:
        bisect.insort(self._events, event)

    def evict_through(self, cutoff: float) -> None:
        """Drop events with ``timestamp <= cutoff``."""
        index = bisect.bisect_right(self._events, cutoff, key=_timestamp)
        del self._events[:index]

    def stats(self, now: float) -> tuple[WindowStats, ...]:
        """Return one ``WindowStats`` per window ending at ``now``."""
        hi = bisect.bisect_right(self._events, now, key=_timestamp)
        result = []
        for name, duration in self.windows:
            lo = bisect.bisect_right(self._events, now - duration, key=_timestamp)
            in_window = self._events[lo:hi]
            latencies = sorted(event.latency_ms for event in in_window)
            count = len(in_window)
            errors = sum(1 for event in in_window if event.is_error)
            result.append(
                WindowStats(
                    window=name,
                    duration_s=duration,
                    count=count,
                    errors=errors,
                    p50_ms=nearest_rank(latencies, 50),
                    p95_ms=nearest_rank(latencies, 95),
                    p99_ms=nearest_rank(latencies, 99),
                    error_rate=error_rate(errors, count),
                    burn_rate=burn_rate(errors, count, self.slo_target),
                )
            )
        return tuple(result)
