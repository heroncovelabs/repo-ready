"""Sliding time-window aggregation with nearest-rank percentiles and burn rates.

Pure standard library.  :class:`SlidingWindowAggregator` accepts request
events ``(timestamp, latency_ms, is_error)`` and answers, for each window in
:data:`WINDOWS` (5 minutes, 1 hour and 6 hours), how many requests fell in the
window, how many failed, the exact nearest-rank p50/p95/p99 latency and the
error-budget burn rate.

Definitions:

- A window ending at ``end`` covers the half-open interval ``(end - seconds,
  end]``.  ``end`` is the aggregator watermark (the newest accepted timestamp)
  unless an explicit ``now`` is given.
- Nearest rank: for ``n`` sorted values and percentile ``p`` the result is the
  value at 1-based rank ``ceil(p * n / 100)``.  No values gives ``None``.
- Error rate is ``errors / total``; burn rate is ``error_rate / (1 - slo_target)``.
  Zero traffic gives an error rate and burn rate of ``0.0``.

Out-of-order events: an event whose timestamp is at least ``lateness_seconds``
behind the watermark is dropped and counted in ``late_dropped``; anything newer
(or within the lateness horizon) is kept in its correct window.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

__all__ = [
    "WINDOWS",
    "WindowStats",
    "SlidingWindowAggregator",
    "nearest_rank_percentile",
]

#: Aggregation windows as ``(label, seconds)``, shortest first.
WINDOWS: tuple[tuple[str, int], ...] = (("5m", 300), ("1h", 3600), ("6h", 21600))


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def nearest_rank_percentile(values: Iterable[float], percent: float) -> Optional[float]:
    """Return the exact nearest-rank percentile of ``values``.

    ``percent`` must be in ``(0, 100]``.  Returns ``None`` for an empty input.
    """
    number = _finite_number(percent, "percent")
    if not 0 < number <= 100:
        raise ValueError(f"percent must be in (0, 100], got {percent!r}")
    ordered = sorted(_finite_number(v, "value") for v in values)
    if not ordered:
        return None
    rank = math.ceil(Decimal(repr(number)) * len(ordered) / Decimal(100))
    return ordered[max(rank, 1) - 1]


@dataclass(frozen=True)
class WindowStats:
    """Aggregated figures for one window.  Percentiles are ``None`` when empty."""

    window: str
    seconds: int
    total: int
    errors: int
    error_rate: float
    p50_ms: Optional[float]
    p95_ms: Optional[float]
    p99_ms: Optional[float]
    burn_rate: float


class SlidingWindowAggregator:
    """Keep recent events and report per-window statistics.

    ``slo_target`` is the availability objective, strictly between 0 and 1.
    ``lateness_seconds`` is the out-of-order tolerance (zero or more).
    """

    def __init__(self, slo_target: float = 0.999, lateness_seconds: float = 0.0) -> None:
        target = _finite_number(slo_target, "slo_target")
        if not 0 < target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
        lateness = _finite_number(lateness_seconds, "lateness_seconds")
        if lateness < 0:
            raise ValueError(f"lateness_seconds must be >= 0, got {lateness_seconds!r}")
        self.slo_target = target
        self.lateness_seconds = lateness
        self.watermark: Optional[float] = None
        self.accepted = 0
        self.late_dropped = 0
        self._events: list[tuple[float, float, bool]] = []
        self._retention = float(WINDOWS[-1][1]) + lateness

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> bool:
        """Record one event.  Returns ``False`` when it was too late to keep."""
        ts = _finite_number(timestamp, "timestamp")
        latency = _finite_number(latency_ms, "latency_ms")
        if latency < 0:
            raise ValueError(f"latency_ms must be >= 0, got {latency_ms!r}")
        if not isinstance(is_error, bool):
            raise TypeError("is_error must be a bool")
        if self.watermark is not None and ts < self.watermark - self.lateness_seconds:
            self.late_dropped += 1
            return False
        if self.watermark is None or ts > self.watermark:
            self.watermark = ts
            cutoff = self.watermark - self._retention
            self._events = [event for event in self._events if event[0] > cutoff]
        if ts > self.watermark - self._retention:
            self._events.append((ts, latency, is_error))
        self.accepted += 1
        return True

    def stats(self, window_seconds: int, now: Optional[float] = None) -> WindowStats:
        """Statistics for the window of ``window_seconds`` ending at ``now``."""
        if isinstance(window_seconds, bool) or not isinstance(window_seconds, int):
            raise TypeError("window_seconds must be an int")
        if window_seconds <= 0:
            raise ValueError(f"window_seconds must be positive, got {window_seconds!r}")
        label = next((name for name, secs in WINDOWS if secs == window_seconds), f"{window_seconds}s")
        end = now if now is not None else self.watermark
        if end is None:
            return self._empty(label, window_seconds)
        end = _finite_number(end, "now")
        start = end - window_seconds
        latencies = [lat for ts, lat, _ in self._events if start < ts <= end]
        errors = sum(1 for ts, _, err in self._events if start < ts <= end and err)
        total = len(latencies)
        if total == 0:
            return self._empty(label, window_seconds)
        error_rate = errors / total
        return WindowStats(
            window=label,
            seconds=window_seconds,
            total=total,
            errors=errors,
            error_rate=error_rate,
            p50_ms=nearest_rank_percentile(latencies, 50),
            p95_ms=nearest_rank_percentile(latencies, 95),
            p99_ms=nearest_rank_percentile(latencies, 99),
            burn_rate=error_rate / (1.0 - self.slo_target),
        )

    def all_stats(self, now: Optional[float] = None) -> tuple[WindowStats, ...]:
        """Statistics for every window in :data:`WINDOWS`, shortest first."""
        return tuple(self.stats(seconds, now) for _, seconds in WINDOWS)

    def _empty(self, label: str, seconds: int) -> WindowStats:
        return WindowStats(
            window=label,
            seconds=seconds,
            total=0,
            errors=0,
            error_rate=0.0,
            p50_ms=None,
            p95_ms=None,
            p99_ms=None,
            burn_rate=0.0,
        )
