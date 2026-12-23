"""Sliding time-window aggregation for SLO latency and error-budget tracking.

Pure standard library.  A :class:`SlidingWindowAggregator` stores request
events (timestamp in epoch seconds, latency in milliseconds and an error
flag) ordered by timestamp, so events may arrive out of order.  For each
window in :data:`DEFAULT_WINDOWS` (5m, 1h, 6h) :meth:`SlidingWindowAggregator.stats`
reports the request and error counts, exact nearest-rank p50/p95/p99
latencies and the error-budget burn rate over the half-open interval
``(now - window, now]``.

Windows without traffic report zero counts, ``None`` percentiles and a burn
rate of ``0.0`` instead of dividing by zero.  Events tied on timestamp keep
their arrival order, so identical inputs always yield identical results.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_WINDOWS",
    "PERCENTILES",
    "Event",
    "SlidingWindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank_percentile",
]

#: Window label to length in seconds, shortest first.
DEFAULT_WINDOWS: Mapping[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

#: Percentiles reported for every window.
PERCENTILES: tuple[int, ...] = (50, 95, 99)


@dataclass(frozen=True)
class Event:
    """One request observation."""

    timestamp: float
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics for one window ending at ``end``."""

    window: str
    end: float
    requests: int
    errors: int
    error_rate: float
    burn_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


def nearest_rank_percentile(sorted_values: Sequence[float], percentile: float) -> float | None:
    """Return the nearest-rank ``percentile`` of ascending ``sorted_values``.

    The rank is ``ceil(percentile / 100 * n)`` clamped to at least 1, so the
    result is always an observed value.  An empty sequence yields ``None``.
    """
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    if not sorted_values:
        return None
    rank = max(1, math.ceil(percentile / 100 * len(sorted_values)))
    return sorted_values[rank - 1]


def burn_rate(errors: int, requests: int, slo_target: float) -> float:
    """Return how fast the error budget is consumed (1.0 means exactly on budget).

    Zero traffic burns no budget and yields ``0.0``.
    """
    if not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
    if requests == 0:
        return 0.0
    return (errors / requests) / (1 - slo_target)


class SlidingWindowAggregator:
    """Timestamp-ordered event store answering per-window SLO queries."""

    def __init__(self, slo_target: float, windows: Mapping[str, int] = DEFAULT_WINDOWS) -> None:
        if not 0 < slo_target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
        if not windows or any(length <= 0 for length in windows.values()):
            raise ValueError("windows must be non-empty with positive lengths")
        self.slo_target = slo_target
        self.windows = dict(windows)
        self._timestamps: list[float] = []
        self._events: list[Event] = []

    def __len__(self) -> int:
        return len(self._events)

    def add(self, event: Event) -> None:
        """Insert ``event`` in timestamp order, after any events with the same timestamp."""
        index = bisect.bisect_right(self._timestamps, event.timestamp)
        self._timestamps.insert(index, event.timestamp)
        self._events.insert(index, event)

    def prune(self, now: float) -> None:
        """Drop events too old to fall in the longest window ending at ``now``."""
        cutoff = bisect.bisect_right(self._timestamps, now - max(self.windows.values()))
        del self._timestamps[:cutoff]
        del self._events[:cutoff]

    def stats(self, window: str, now: float) -> WindowStats:
        """Return metrics for events with ``now - length < timestamp <= now``."""
        length = self.windows[window]
        start = bisect.bisect_right(self._timestamps, now - length)
        end = bisect.bisect_right(self._timestamps, now)
        events = self._events[start:end]
        requests = len(events)
        errors = sum(1 for event in events if event.is_error)
        latencies = sorted(event.latency_ms for event in events)
        p50, p95, p99 = (nearest_rank_percentile(latencies, p) for p in PERCENTILES)
        return WindowStats(
            window=window,
            end=now,
            requests=requests,
            errors=errors,
            error_rate=errors / requests if requests else 0.0,
            burn_rate=burn_rate(errors, requests, self.slo_target),
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
        )

    def all_stats(self, now: float) -> dict[str, WindowStats]:
        """Return :meth:`stats` for every configured window, shortest first."""
        ordered = sorted(self.windows, key=lambda label: (self.windows[label], label))
        return {label: self.stats(label, now) for label in ordered}
