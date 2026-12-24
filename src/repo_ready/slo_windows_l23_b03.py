"""Deterministic sliding time-window aggregation for SLO tracking.

A :class:`SlidingWindowAggregator` stores request events ordered by timestamp
(insertion order breaks ties) so out-of-order arrivals are placed correctly.
:meth:`SlidingWindowAggregator.stats` summarises the half-open window
``(now - window_s, now]`` with exact nearest-rank p50/p95/p99 latencies and the
error-budget burn rate.  Windows without traffic report zero requests, a zero
burn rate and ``None`` percentiles instead of dividing by zero.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass

WINDOWS: dict[str, float] = {"5m": 300.0, "1h": 3600.0, "6h": 21600.0}
PERCENTILES = (50, 95, 99)


def nearest_rank_percentile(values: Sequence[float], pct: float) -> float | None:
    """Return the nearest-rank ``pct`` percentile of ``values``.

    The result is always an observed value: the element at rank
    ``ceil(pct / 100 * n)`` (at least 1) of the sorted values.  Returns
    ``None`` for an empty sequence.
    """
    if not 0 < pct <= 100:
        raise ValueError("pct must be in (0, 100]")
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def burn_rate(errors: int, requests: int, slo_target: float) -> float:
    """Return how fast the error budget is consumed relative to the SLO.

    A burn rate of 1.0 spends exactly the budget allowed by ``slo_target``
    (e.g. 0.999); zero traffic burns nothing and returns 0.0.
    """
    if not 0 < slo_target < 1:
        raise ValueError("slo_target must be in (0, 1)")
    if requests <= 0:
        return 0.0
    return (errors / requests) / (1 - slo_target)


@dataclass(frozen=True)
class WindowStats:
    """Aggregated request statistics for one time window."""

    window: str
    requests: int
    errors: int
    error_rate: float
    burn_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


class SlidingWindowAggregator:
    """Timestamp-ordered event store answering sliding-window queries."""

    def __init__(self) -> None:
        # (timestamp, sequence, latency_ms, is_error); the sequence number keeps
        # ordering of equal timestamps stable and deterministic.
        self._events: list[tuple[float, int, float, bool]] = []
        self._seq = 0

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> None:
        """Insert one event at its timestamp position."""
        bisect.insort(self._events, (timestamp, self._seq, latency_ms, is_error))
        self._seq += 1

    def evict_before(self, cutoff: float) -> None:
        """Drop events with ``timestamp <= cutoff``; they fall outside every window."""
        index = bisect.bisect_right(self._events, (cutoff, math.inf))
        del self._events[:index]

    def stats(
        self, window: str, window_s: float, now: float, slo_target: float
    ) -> WindowStats:
        """Summarise the events in ``(now - window_s, now]``."""
        start = bisect.bisect_right(self._events, (now - window_s, math.inf))
        end = bisect.bisect_right(self._events, (now, math.inf))
        selected = self._events[start:end]
        requests = len(selected)
        errors = sum(1 for event in selected if event[3])
        latencies = [event[2] for event in selected]
        p50, p95, p99 = (nearest_rank_percentile(latencies, pct) for pct in PERCENTILES)
        return WindowStats(
            window=window,
            requests=requests,
            errors=errors,
            error_rate=errors / requests if requests else 0.0,
            burn_rate=burn_rate(errors, requests, slo_target),
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
        )
