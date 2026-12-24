"""Deterministic sliding time-window aggregation for SLO tracking.

Pure standard library.  A :class:`SlidingWindowAggregator` stores individual
request observations ``(timestamp, latency_ms, is_error)`` and answers
:func:`SlidingWindowAggregator.stats` queries for any window in
:data:`WINDOWS` (``5m``, ``1h``, ``6h``).  A window of ``W`` seconds ending at
``now`` covers the half-open interval ``(now - W, now]``.

Latency percentiles use the exact *nearest-rank* method: for ``n`` sorted
values the ``p``-th percentile is the value at 1-based rank
``ceil(p / 100 * n)`` (at least 1).  No interpolation is performed, so every
reported percentile is an observed latency.

The error-budget burn rate is ``error_rate / (1 - slo_target)``: a burn rate
of ``1.0`` consumes the budget exactly over the SLO period.  Windows with no
traffic report ``0`` requests, ``0.0`` error rate and burn rate, and ``None``
percentiles instead of dividing by zero.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "PERCENTILES",
    "WINDOWS",
    "SlidingWindowAggregator",
    "WindowStats",
    "burnRate",
    "nearestRankPercentile",
    "windowSeconds",
]

#: Supported windows, in report order, mapped to their length in seconds.
WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

#: Percentiles reported for every window.
PERCENTILES: tuple[int, ...] = (50, 95, 99)


def windowSeconds(window: str) -> int:
    """Return the length in seconds of a named window, or raise ``KeyError``."""
    try:
        return WINDOWS[window]
    except KeyError:
        raise KeyError(f"unknown window {window!r}; expected one of {sorted(WINDOWS)}") from None


def nearestRankPercentile(values: Sequence[float], percentile: float) -> float | None:
    """Return the exact nearest-rank ``percentile`` of ``values``.

    ``values`` need not be sorted.  Returns ``None`` for an empty sequence.
    ``percentile`` must lie in ``(0, 100]``.
    """
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise TypeError("percentile must be a number")
    if not (0 < percentile <= 100):
        raise ValueError("percentile must be in (0, 100]")
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered) / 100))
    return ordered[rank - 1]


def burnRate(errors: int, total: int, slo_target: float) -> float:
    """Return the error-budget burn rate, ``0.0`` when there is no traffic."""
    if not (0 < slo_target < 1):
        raise ValueError("slo_target must be strictly between 0 and 1")
    if total <= 0:
        return 0.0
    # Round away float noise such as ``1 - 0.999 == 0.0010000000000000009`` so
    # thresholds like 14.4 compare exactly.
    budget = round(1.0 - slo_target, 12)
    return errors / (total * budget)


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics for one window."""

    window: str
    start: float
    end: float
    requests: int
    errors: int
    error_rate: float
    burn_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None

    def toDict(self) -> dict[str, Any]:
        return asdict(self)


class SlidingWindowAggregator:
    """Keep observations in timestamp order and aggregate them per window.

    Observations may arrive out of order; they are inserted at their sorted
    position (ties keep arrival order), so results never depend on arrival
    order.  :meth:`evictBefore` drops observations that no window can reach.
    """

    def __init__(self, slo_target: float = 0.999) -> None:
        if not (0 < slo_target < 1):
            raise ValueError("slo_target must be strictly between 0 and 1")
        self.slo_target = slo_target
        self._keys: list[tuple[float, int]] = []
        self._events: list[tuple[float, float, bool]] = []
        self._seq = 0

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> None:
        key = (float(timestamp), self._seq)
        self._seq += 1
        index = bisect.bisect_right(self._keys, key)
        self._keys.insert(index, key)
        self._events.insert(index, (float(timestamp), float(latency_ms), bool(is_error)))

    def extend(self, observations: Iterable[tuple[float, float, bool]]) -> None:
        for timestamp, latency_ms, is_error in observations:
            self.add(timestamp, latency_ms, is_error)

    def evictBefore(self, cutoff: float) -> int:
        """Drop observations with ``timestamp <= cutoff``; return how many."""
        index = bisect.bisect_right(self._keys, (float(cutoff), math.inf))
        if index:
            del self._keys[:index]
            del self._events[:index]
        return index

    def _slice(self, start: float, end: float) -> list[tuple[float, float, bool]]:
        lo = bisect.bisect_right(self._keys, (start, math.inf))
        hi = bisect.bisect_right(self._keys, (end, math.inf))
        return self._events[lo:hi]

    def stats(self, window: str, now: float) -> WindowStats:
        """Aggregate observations in ``(now - window, now]``."""
        length = windowSeconds(window)
        end = float(now)
        start = end - length
        events = self._slice(start, end)
        total = len(events)
        errors = sum(1 for _, _, is_error in events if is_error)
        latencies = sorted(latency for _, latency, _ in events)
        p50, p95, p99 = (nearestRankPercentile(latencies, p) for p in PERCENTILES)
        return WindowStats(
            window=window,
            start=start,
            end=end,
            requests=total,
            errors=errors,
            error_rate=(errors / total) if total else 0.0,
            burn_rate=burnRate(errors, total, self.slo_target),
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
        )

    def allStats(self, now: float) -> dict[str, WindowStats]:
        """Return :meth:`stats` for every window in :data:`WINDOWS` order."""
        return {window: self.stats(window, now) for window in WINDOWS}
