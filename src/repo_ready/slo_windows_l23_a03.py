"""Deterministic sliding time-window aggregation for SLO tracking.

Pure standard library.  A :class:`WindowAggregator` holds request events
(timestamp in epoch seconds, latency in milliseconds, error flag) and reports
one :class:`WindowStats` per window in :data:`WINDOWS` (5m, 1h and 6h by
default).  A window of size ``s`` evaluated at ``now`` covers the half-open
interval ``(now - s, now]``.

Events may be added in any order; they are kept sorted by timestamp, so the
result depends only on the set of events and ``now``.  Percentiles use the
exact nearest-rank method (:func:`nearest_rank`) and burn rates are computed
with exact rational arithmetic (:func:`burn_rate`), so a 0.999 SLO with a
1.44% error rate yields exactly 14.4.  A window without traffic reports zero
requests, a zero error and burn rate and ``None`` percentiles instead of
dividing by zero.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "PERCENTILES",
    "WINDOWS",
    "WindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank",
]

#: Window name to size in seconds, in report order.
WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

#: Latency percentiles reported for every window.
PERCENTILES: tuple[int, ...] = (50, 95, 99)


def nearest_rank(values: Sequence[float], percentile: int) -> float | None:
    """Return the nearest-rank ``percentile`` (1-100) of ``values``.

    The result is always one of the input values: the element at rank
    ``ceil(percentile / 100 * n)`` of the sorted values.  Integer arithmetic
    keeps the rank exact.  Returns ``None`` for an empty sequence.
    """
    if isinstance(percentile, bool) or not isinstance(percentile, int):
        raise TypeError("percentile must be an integer")
    if not 1 <= percentile <= 100:
        raise ValueError("percentile must be between 1 and 100")
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-percentile * len(ordered) // 100)
    return ordered[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget of ``slo_target`` is being spent.

    A burn rate of 1.0 spends exactly the budget over the SLO period.  Zero
    traffic burns nothing and returns 0.0.
    """
    if not 0 < slo_target < 1:
        raise ValueError("slo_target must be strictly between 0 and 1")
    if total == 0:
        return 0.0
    budget = 1 - Fraction(str(slo_target))
    return float(Fraction(errors, total) / budget)


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics for one sliding window."""

    window: str
    total: int
    errors: int
    error_rate: float
    burn_rate: float
    p50: float | None
    p95: float | None
    p99: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "total": self.total,
            "errors": self.errors,
            "error_rate": round(self.error_rate, 6),
            "burn_rate": round(self.burn_rate, 6),
            "p50": self.p50,
            "p95": self.p95,
            "p99": self.p99,
        }


def _timestamp(event: tuple[float, float, bool]) -> float:
    return event[0]


class WindowAggregator:
    """Sorted event store that reports stats for several sliding windows."""

    def __init__(self, slo_target: float, windows: Mapping[str, int] = WINDOWS) -> None:
        if not 0 < slo_target < 1:
            raise ValueError("slo_target must be strictly between 0 and 1")
        if not windows or any(size <= 0 for size in windows.values()):
            raise ValueError("windows must be a non-empty mapping of positive sizes")
        self.slo_target = slo_target
        self.windows = dict(windows)
        self._max_window = max(self.windows.values())
        self._events: list[tuple[float, float, bool]] = []

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> None:
        """Insert an event, keeping events sorted even when out of order."""
        bisect.insort(self._events, (timestamp, latency_ms, is_error))

    def evict(self, now: float) -> None:
        """Drop events too old to fall inside any window evaluated at ``now``."""
        cutoff = bisect.bisect_right(self._events, now - self._max_window, key=_timestamp)
        del self._events[:cutoff]

    def snapshot(self, now: float) -> dict[str, WindowStats]:
        """Return stats for every window ending at ``now``, in window order."""
        end = bisect.bisect_right(self._events, now, key=_timestamp)
        stats: dict[str, WindowStats] = {}
        for name, size in self.windows.items():
            start = bisect.bisect_right(self._events, now - size, key=_timestamp)
            events = self._events[start:end]
            total = len(events)
            errors = sum(1 for _, _, is_error in events if is_error)
            latencies = [latency for _, latency, _ in events]
            p50, p95, p99 = (nearest_rank(latencies, p) for p in PERCENTILES)
            stats[name] = WindowStats(
                window=name,
                total=total,
                errors=errors,
                error_rate=errors / total if total else 0.0,
                burn_rate=burn_rate(errors, total, self.slo_target),
                p50=p50,
                p95=p95,
                p99=p99,
            )
        return stats
