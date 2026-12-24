"""Deterministic sliding time-window latency and error-budget aggregation.

Pure standard library.  :class:`SlidingWindowAggregator` stores request
events (timestamp in epoch seconds, latency in milliseconds, error flag) in
timestamp order and summarises them over the :data:`WINDOWS` (5m, 1h, 6h)
ending at an evaluation time ``now``.  A window covers the half-open interval
``(now - window_s, now]``.

Events may arrive out of order.  The aggregator tracks a watermark (the
largest timestamp seen so far) and accepts an event only when its timestamp is
no older than ``watermark - lateness_s``; older events are rejected so the
caller can count them.  Events that fall out of the longest window behind the
watermark are evicted, keeping memory bounded.

Percentiles use the exact nearest-rank method and burn rates divide the
observed error rate by the error budget ``1 - slo_target``.  A window with no
traffic has no percentiles (``None``), an error rate of ``0.0`` and a burn
rate of ``0.0`` rather than raising :class:`ZeroDivisionError`.
"""

from __future__ import annotations

import math
from bisect import bisect_right, insort
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "PERCENTILES",
    "WINDOWS",
    "SlidingWindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank_percentile",
]

#: Window labels mapped to their length in seconds, shortest first.
WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

#: Latency percentiles reported for every window.
PERCENTILES: tuple[int, ...] = (50, 95, 99)

_LONGEST_WINDOW_S = max(WINDOWS.values())


def nearest_rank_percentile(values: list[float], percentile: float) -> float | None:
    """Return the exact nearest-rank ``percentile`` of ``values``.

    The result is the smallest value such that at least ``percentile`` percent
    of the values are less than or equal to it; ``None`` for no values.
    """
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(percentile / 100 * len(ordered))
    return ordered[rank - 1]


def burn_rate(errors: int, requests: int, slo_target: float) -> float:
    """Return how fast ``errors`` out of ``requests`` consume the error budget.

    A burn rate of ``1.0`` spends the budget exactly over the SLO period; zero
    requests burn nothing.
    """
    _check_slo_target(slo_target)
    if requests <= 0:
        return 0.0
    # Exact rational arithmetic on the decimal target: in floats 1 - 0.99 is
    # slightly above 0.01, which would push a burn exactly at a threshold
    # just below it.
    budget = 1 - Fraction(str(slo_target))
    return float(Fraction(errors, requests) / budget)


def _check_slo_target(slo_target: float) -> None:
    if not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")


@dataclass(frozen=True)
class WindowStats:
    """Summary of the events inside one window ending at the evaluation time."""

    window: str
    window_s: int
    requests: int
    errors: int
    error_rate: float
    burn_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SlidingWindowAggregator:
    """Time-ordered event store answering 5m/1h/6h window queries."""

    def __init__(self, slo_target: float = 0.999, lateness_s: float = 300.0) -> None:
        _check_slo_target(slo_target)
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be non-negative, got {lateness_s!r}")
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.watermark: float | None = None
        # (timestamp, arrival sequence, latency_ms, is_error); the sequence
        # keeps equal timestamps in arrival order so results are deterministic.
        self._events: list[tuple[float, int, float, bool]] = []
        self._sequence = 0

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> bool:
        """Record one event; return ``False`` if it is beyond the lateness horizon."""
        if self.watermark is not None and timestamp < self.watermark - self.lateness_s:
            return False
        insort(self._events, (timestamp, self._sequence, latency_ms, is_error))
        self._sequence += 1
        if self.watermark is None or timestamp > self.watermark:
            self.watermark = timestamp
            self._evict(timestamp - _LONGEST_WINDOW_S)
        return True

    def _evict(self, cutoff: float) -> None:
        stale = bisect_right(self._events, cutoff, key=lambda event: event[0])
        del self._events[:stale]

    def window_stats(self, window: str, now: float) -> WindowStats:
        """Summarise the events in ``window`` (a :data:`WINDOWS` label) ending at ``now``."""
        window_s = WINDOWS[window]
        start = bisect_right(self._events, now - window_s, key=lambda event: event[0])
        end = bisect_right(self._events, now, key=lambda event: event[0])
        selected = self._events[start:end]
        latencies = [event[2] for event in selected]
        requests = len(selected)
        errors = sum(1 for event in selected if event[3])
        p50, p95, p99 = (nearest_rank_percentile(latencies, p) for p in PERCENTILES)
        return WindowStats(
            window=window,
            window_s=window_s,
            requests=requests,
            errors=errors,
            error_rate=errors / requests if requests else 0.0,
            burn_rate=burn_rate(errors, requests, self.slo_target),
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
        )

    def snapshot(self, now: float) -> dict[str, WindowStats]:
        """Return stats for every :data:`WINDOWS` label, shortest window first."""
        return {window: self.window_stats(window, now) for window in WINDOWS}
