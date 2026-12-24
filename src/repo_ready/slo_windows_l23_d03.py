"""Deterministic sliding time-window aggregation for request latency SLOs.

Pure standard library.  A :class:`WindowAggregator` stores request events
(timestamp in seconds, latency in milliseconds, error flag) ordered by
timestamp, so events may be added out of order.  :meth:`WindowAggregator.stats`
summarises the events in the half-open interval ``(now - size, now]`` for one
of the :data:`WINDOWS` sizes:

- exact nearest-rank p50/p95/p99 latency (see :func:`nearest_rank`), which is
  always one of the observed values and never interpolated;
- the error rate and the error-budget burn rate (see :func:`burn_rate`).

A window without traffic reports ``total == 0``, ``None`` percentiles and
zero error and burn rates instead of dividing by zero.
"""

from __future__ import annotations

import math
from bisect import bisect_right, insort
from dataclasses import dataclass

__all__ = [
    "WINDOWS",
    "WindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank",
]

#: Window names mapped to their size in seconds, shortest first.
WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}


def nearest_rank(values: list[float], percentile: float) -> float | None:
    """Return the nearest-rank ``percentile`` of ``values``, or ``None`` if empty.

    The result is the value at 1-based rank ``ceil(percentile / 100 * n)`` of
    the sorted values (rank 1 for ``percentile == 0``).
    """
    if not 0 <= percentile <= 100:
        raise ValueError(f"percentile must be within [0, 100], got {percentile}")
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile / 100 * len(ordered)))
    return ordered[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget of ``slo_target`` is being spent.

    A burn rate of 1.0 spends exactly the budget over the SLO period; zero
    traffic burns nothing and returns 0.0.
    """
    if not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be within (0, 1), got {slo_target}")
    if total == 0:
        return 0.0
    return (errors / total) / (1 - slo_target)


@dataclass(frozen=True)
class WindowStats:
    """Aggregates for one window ending at a given time."""

    window: str
    total: int
    errors: int
    error_rate: float
    burn_rate: float
    p50: float | None
    p95: float | None
    p99: float | None


class WindowAggregator:
    """Timestamp-ordered request events supporting sliding-window queries."""

    def __init__(self) -> None:
        # (timestamp, arrival sequence, latency_ms, is_error); the sequence
        # keeps ordering stable for events sharing a timestamp.
        self._events: list[tuple[float, int, float, bool]] = []
        self._sequence = 0

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> None:
        """Record one event, keeping events ordered by timestamp."""
        insort(self._events, (timestamp, self._sequence, latency_ms, is_error))
        self._sequence += 1

    def evict(self, cutoff: float) -> None:
        """Drop every event with a timestamp at or before ``cutoff``."""
        del self._events[: bisect_right(self._events, cutoff, key=lambda event: event[0])]

    def stats(self, window: str, now: float, slo_target: float) -> WindowStats:
        """Summarise the events in ``(now - WINDOWS[window], now]``."""
        size = WINDOWS[window]
        start = bisect_right(self._events, now - size, key=lambda event: event[0])
        end = bisect_right(self._events, now, key=lambda event: event[0])
        selected = self._events[start:end]
        latencies = [event[2] for event in selected]
        errors = sum(1 for event in selected if event[3])
        total = len(selected)
        return WindowStats(
            window=window,
            total=total,
            errors=errors,
            error_rate=errors / total if total else 0.0,
            burn_rate=burn_rate(errors, total, slo_target),
            p50=nearest_rank(latencies, 50),
            p95=nearest_rank(latencies, 95),
            p99=nearest_rank(latencies, 99),
        )
