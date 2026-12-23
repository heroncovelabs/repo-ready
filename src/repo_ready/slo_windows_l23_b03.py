"""Sliding time-window latency and error aggregation for SLO tracking.

Pure standard library.  :class:`SlidingWindowAggregator` keeps observations
ordered by event time.  Observations may arrive out of order; an observation
whose timestamp is older than ``latest - lateness_seconds`` is refused (the
method returns ``False``) instead of being stored.

:meth:`SlidingWindowAggregator.stats` describes the half-open interval
``(now - window, now]`` and returns exact nearest-rank p50/p95/p99 latencies,
the error rate and the error-budget burn rate.  A window with no traffic
reports zero totals, a zero error rate and a zero burn rate; percentiles are
``None``.  Nothing divides by a zero count.

Burn rate is ``error_rate / (1 - slo_target)``: a burn rate of 1.0 consumes
the error budget exactly at the pace the SLO allows.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "MAX_WINDOW_SECONDS",
    "WINDOW_SECONDS",
    "SlidingWindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank",
]

#: Named analysis windows, in seconds.
WINDOW_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

#: Longest window any aggregator can answer for; older observations are pruned.
MAX_WINDOW_SECONDS: int = max(WINDOW_SECONDS.values())


def _real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _slo_target(value: object) -> float:
    target = _real("slo_target", value)
    if not 0.0 < target < 1.0:
        raise ValueError("slo_target must be strictly between 0 and 1")
    return target


def nearest_rank(sorted_values: list[float], percentile: float) -> Optional[float]:
    """Return the nearest-rank percentile of an ascending list.

    The rank is ``ceil(percentile * n / 100)`` (1-based), clamped to ``[1, n]``.
    An empty list yields ``None``.  ``percentile`` must be in ``(0, 100]``.
    """
    pct = _real("percentile", percentile)
    if not 0.0 < pct <= 100.0:
        raise ValueError("percentile must be in (0, 100]")
    count = len(sorted_values)
    if count == 0:
        return None
    rank = math.ceil(pct * count / 100.0)
    rank = min(max(rank, 1), count)
    return float(sorted_values[rank - 1])


def burn_rate(error_rate: float, slo_target: float) -> float:
    """Return ``error_rate / (1 - slo_target)``."""
    rate = _real("error_rate", error_rate)
    if rate < 0.0 or rate > 1.0:
        raise ValueError("error_rate must be in [0, 1]")
    target = _slo_target(slo_target)
    return rate / (1.0 - target)


@dataclass(frozen=True)
class WindowStats:
    """Aggregated view of one window ending at ``now``."""

    window_seconds: int
    total: int
    errors: int
    error_rate: float
    burn_rate: float
    p50: Optional[float]
    p95: Optional[float]
    p99: Optional[float]


class SlidingWindowAggregator:
    """Event-time sliding-window store with a bounded lateness horizon."""

    def __init__(self, lateness_seconds: float = 0.0) -> None:
        lateness = _real("lateness_seconds", lateness_seconds)
        if lateness < 0.0:
            raise ValueError("lateness_seconds must be >= 0")
        self._lateness = lateness
        self._timestamps: list[float] = []
        self._observations: list[tuple[float, float, bool]] = []
        self._latest: Optional[float] = None

    @property
    def latest(self) -> Optional[float]:
        """Largest event timestamp accepted so far, or ``None``."""
        return self._latest

    def __len__(self) -> int:
        return len(self._timestamps)

    def add(self, timestamp: float, latency_ms: float, is_error: bool = False) -> bool:
        """Store one observation.  Return ``False`` if it is too late to keep."""
        ts = _real("timestamp", timestamp)
        latency = _real("latency_ms", latency_ms)
        if latency < 0.0:
            raise ValueError("latency_ms must be >= 0")
        if self._latest is not None and ts < self._latest - self._lateness:
            return False
        index = bisect_right(self._timestamps, ts)
        self._timestamps.insert(index, ts)
        self._observations.insert(index, (ts, latency, bool(is_error)))
        if self._latest is None or ts > self._latest:
            self._latest = ts
        cutoff = self._latest - self._lateness - MAX_WINDOW_SECONDS
        drop = bisect_left(self._timestamps, cutoff)
        if drop:
            del self._timestamps[:drop]
            del self._observations[:drop]
        return True

    def stats(
        self,
        window_seconds: int,
        slo_target: float,
        now: Optional[float] = None,
    ) -> WindowStats:
        """Describe the window ``(now - window_seconds, now]``.

        ``now`` defaults to :attr:`latest`; with no observations at all it
        defaults to ``0.0``, which yields an empty window.
        """
        if isinstance(window_seconds, bool) or not isinstance(window_seconds, int):
            raise TypeError("window_seconds must be an int")
        if not 0 < window_seconds <= MAX_WINDOW_SECONDS:
            raise ValueError(f"window_seconds must be in (0, {MAX_WINDOW_SECONDS}]")
        target = _slo_target(slo_target)
        if now is None:
            end = self._latest if self._latest is not None else 0.0
        else:
            end = _real("now", now)

        lo = bisect_right(self._timestamps, end - window_seconds)
        hi = bisect_right(self._timestamps, end)
        window = self._observations[lo:hi]
        total = len(window)
        errors = sum(1 for _, _, is_error in window if is_error)
        error_rate = errors / total if total else 0.0
        latencies = sorted(latency for _, latency, _ in window)
        return WindowStats(
            window_seconds=window_seconds,
            total=total,
            errors=errors,
            error_rate=error_rate,
            burn_rate=error_rate / (1.0 - target),
            p50=nearest_rank(latencies, 50),
            p95=nearest_rank(latencies, 95),
            p99=nearest_rank(latencies, 99),
        )
