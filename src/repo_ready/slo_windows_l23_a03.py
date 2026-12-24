"""Deterministic sliding time-window aggregation for SLO tracking.

Pure standard library.  :class:`SlidingWindowAggregator` keeps a sorted
buffer of ``(timestamp, latency_ms, is_error)`` events and answers, for each
configured window (by default :data:`DEFAULT_WINDOWS`: 5m, 1h and 6h), the
request count, error count, error rate, exact nearest-rank p50/p95/p99
latency and the error-budget burn rate.

A window named ``w`` of ``seconds`` evaluated at time ``now`` covers the
half-open interval ``(now - seconds, now]``.  ``now`` defaults to the
aggregator's watermark: the largest timestamp accepted so far.

Out-of-order events are accepted as long as they are no older than
``watermark - lateness_seconds``; older events are rejected (``add`` returns
``False``) and counted in :attr:`SlidingWindowAggregator.late_events`.
Windows with no traffic report zero counts, ``None`` percentiles and a burn
rate of ``0.0`` rather than dividing by zero.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "DEFAULT_SLO_TARGET",
    "DEFAULT_WINDOWS",
    "PERCENTILES",
    "SlidingWindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank_percentile",
]

#: Window name -> length in seconds, in report order.
DEFAULT_WINDOWS: Mapping[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
#: Percentiles reported for every window.
PERCENTILES: tuple[int, ...] = (50, 95, 99)
#: Default availability objective (99.9 %).
DEFAULT_SLO_TARGET = 0.999


def _check_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def nearest_rank_percentile(values: Sequence[float], percentile: float) -> float | None:
    """Return the exact nearest-rank ``percentile`` of ``values``.

    The nearest-rank method picks the value at 1-based rank
    ``ceil(percentile / 100 * n)`` (at least 1) of the sorted values, so the
    result is always one of the observed values.  Returns ``None`` for an
    empty sequence.
    """
    pct = _check_finite("percentile", percentile)
    if not 0 < pct <= 100:
        raise ValueError("percentile must be in (0, 100]")
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float = DEFAULT_SLO_TARGET) -> float:
    """Return the error-budget burn rate: observed error rate / budget.

    The budget is ``1 - slo_target``.  A burn rate of ``1.0`` spends the
    budget exactly over the SLO period.  Zero traffic yields ``0.0``.
    """
    target = _check_finite("slo_target", slo_target)
    if not 0 < target < 1:
        raise ValueError("slo_target must be in (0, 1)")
    if total < 0 or errors < 0 or errors > total:
        raise ValueError("errors must be between 0 and total")
    if total == 0:
        return 0.0
    return (errors / total) / (1.0 - target)


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics for one window."""

    window: str
    seconds: int
    total: int
    errors: int
    error_rate: float
    p50: float | None
    p95: float | None
    p99: float | None
    burn_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SlidingWindowAggregator:
    """Sorted event buffer answering per-window SLO statistics."""

    def __init__(
        self,
        *,
        windows: Mapping[str, int] | None = None,
        slo_target: float = DEFAULT_SLO_TARGET,
        lateness_seconds: float = 60.0,
    ) -> None:
        windows = dict(DEFAULT_WINDOWS if windows is None else windows)
        if not windows:
            raise ValueError("at least one window is required")
        for name, seconds in windows.items():
            if not isinstance(name, str) or not name:
                raise ValueError("window names must be non-empty strings")
            if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
                raise ValueError(f"window {name!r} must be a positive integer of seconds")
        burn_rate(0, 0, slo_target)  # validates the target
        lateness = _check_finite("lateness_seconds", lateness_seconds)
        if lateness < 0:
            raise ValueError("lateness_seconds must be non-negative")
        self.windows: dict[str, int] = windows
        self.slo_target = float(slo_target)
        self.lateness_seconds = lateness
        self.watermark: float | None = None
        self.late_events = 0
        self._events: list[tuple[float, int, float, bool]] = []
        self._seq = 0
        self._horizon = max(windows.values()) + lateness

    def __len__(self) -> int:
        return len(self._events)

    def is_late(self, timestamp: float) -> bool:
        """Return whether ``timestamp`` falls outside the lateness horizon."""
        return self.watermark is not None and timestamp < self.watermark - self.lateness_seconds

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> bool:
        """Record one event; return ``False`` if it was rejected as too late."""
        ts = _check_finite("timestamp", timestamp)
        latency = _check_finite("latency_ms", latency_ms)
        if latency < 0:
            raise ValueError("latency_ms must be non-negative")
        if self.is_late(ts):
            self.late_events += 1
            return False
        # The sequence number keeps ordering of equal timestamps stable.
        bisect.insort(self._events, (ts, self._seq, latency, bool(is_error)))
        self._seq += 1
        if self.watermark is None or ts > self.watermark:
            self.watermark = ts
            self._prune()
        return True

    def _prune(self) -> None:
        assert self.watermark is not None
        cutoff = self.watermark - self._horizon
        index = bisect.bisect_right(self._events, (cutoff, math.inf))
        if index:
            del self._events[:index]

    def stats(self, window: str, now: float | None = None) -> WindowStats:
        """Return statistics for ``window`` over ``(now - seconds, now]``."""
        if window not in self.windows:
            raise KeyError(window)
        seconds = self.windows[window]
        if now is None:
            now = self.watermark
        if now is None:
            selected: list[tuple[float, int, float, bool]] = []
        else:
            now = _check_finite("now", now)
            lo = bisect.bisect_right(self._events, (now - seconds, math.inf))
            hi = bisect.bisect_right(self._events, (now, math.inf))
            selected = self._events[lo:hi]
        latencies = [event[2] for event in selected]
        total = len(selected)
        errors = sum(1 for event in selected if event[3])
        p50, p95, p99 = (nearest_rank_percentile(latencies, p) for p in PERCENTILES)
        return WindowStats(
            window=window,
            seconds=seconds,
            total=total,
            errors=errors,
            error_rate=(errors / total) if total else 0.0,
            p50=p50,
            p95=p95,
            p99=p99,
            burn_rate=burn_rate(errors, total, self.slo_target),
        )

    def all_stats(self, now: float | None = None) -> dict[str, WindowStats]:
        """Return :meth:`stats` for every window, in configured order."""
        return {name: self.stats(name, now) for name in self.windows}
