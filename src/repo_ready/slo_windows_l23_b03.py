"""Deterministic sliding time-window aggregation for SLO tracking.

Pure standard library.  A :class:`SlidingWindowAggregator` keeps the request
samples of one series (for example one service route) ordered by timestamp
and answers :meth:`~SlidingWindowAggregator.stats` queries for the windows in
:data:`WINDOWS` (5 minutes, 1 hour and 6 hours).  A window ending at ``now``
covers the half-open interval ``(now - size, now]``.

Percentiles use the exact nearest-rank method (:func:`nearest_rank`), so every
reported latency is an observed sample.  The burn rate (:func:`burn_rate`) is
the observed error rate divided by the error budget ``1 - slo_target``; a
window without traffic has an error rate and burn rate of ``0.0`` and no
percentiles.

Samples may arrive out of order.  An aggregator accepts a sample unless it is
older than its watermark, ``max_timestamp - lateness_s``; rejected samples are
counted in :attr:`~SlidingWindowAggregator.late_events`.  Samples that can no
longer fall inside the longest window are pruned, so memory stays bounded by
the traffic of the last six hours.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "PERCENTILES",
    "WINDOWS",
    "SlidingWindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank",
]

#: Window name to length in seconds, shortest first.
WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

#: Percentiles reported for every window.
PERCENTILES: tuple[int, ...] = (50, 95, 99)

_LONGEST_WINDOW_S = max(WINDOWS.values())


def nearest_rank(sorted_values: Sequence[float], percentile: float) -> float | None:
    """Return the nearest-rank ``percentile`` of ascending ``sorted_values``.

    The rank is ``ceil(percentile / 100 * n)`` (at least 1); an empty sequence
    yields ``None``.
    """
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    if not sorted_values:
        return None
    rank = max(1, math.ceil(percentile / 100 * len(sorted_values)))
    return sorted_values[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget is consumed; ``0.0`` without traffic.

    A burn rate of ``1.0`` spends exactly the budget over the SLO period.
    """
    if not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
    if total == 0:
        return 0.0
    return (errors / total) / (1 - slo_target)


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics of one window ending at ``end``."""

    window: str
    end: float
    total: int
    errors: int
    error_rate: float
    burn_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "window": self.window,
            "end": self.end,
            "total": self.total,
            "errors": self.errors,
            "error_rate": self.error_rate,
            "burn_rate": self.burn_rate,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
        }


class SlidingWindowAggregator:
    """Timestamp-ordered samples of one series with a lateness horizon."""

    def __init__(self, lateness_s: float = 60.0) -> None:
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be non-negative, got {lateness_s!r}")
        self.lateness_s = lateness_s
        self.max_timestamp: float | None = None
        self.late_events = 0
        # (timestamp, arrival sequence, latency_ms, is_error); the sequence
        # keeps ordering stable for equal timestamps.
        self._samples: list[tuple[float, int, float, bool]] = []
        self._sequence = 0

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def watermark(self) -> float | None:
        """Oldest timestamp still accepted, or ``None`` before any sample."""
        if self.max_timestamp is None:
            return None
        return self.max_timestamp - self.lateness_s

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> bool:
        """Record a sample; return ``False`` if it is beyond the lateness horizon."""
        watermark = self.watermark
        if watermark is not None and timestamp < watermark:
            self.late_events += 1
            return False
        bisect.insort(self._samples, (timestamp, self._sequence, latency_ms, is_error))
        self._sequence += 1
        if self.max_timestamp is None or timestamp > self.max_timestamp:
            self.max_timestamp = timestamp
            self._prune(timestamp - _LONGEST_WINDOW_S)
        return True

    def _prune(self, cutoff: float) -> None:
        # Samples at or before the cutoff cannot fall in any window ending at
        # or after max_timestamp.
        index = bisect.bisect_right(self._samples, (cutoff, math.inf))
        del self._samples[:index]

    def stats(self, window: str, now: float, slo_target: float) -> WindowStats:
        """Aggregate the samples in ``(now - WINDOWS[window], now]``."""
        if window not in WINDOWS:
            raise KeyError(f"unknown window {window!r}; expected one of {sorted(WINDOWS)}")
        start = bisect.bisect_right(self._samples, (now - WINDOWS[window], math.inf))
        stop = bisect.bisect_right(self._samples, (now, math.inf))
        selected = self._samples[start:stop]
        total = len(selected)
        errors = sum(1 for sample in selected if sample[3])
        latencies = sorted(sample[2] for sample in selected)
        p50, p95, p99 = (nearest_rank(latencies, pct) for pct in PERCENTILES)
        return WindowStats(
            window=window,
            end=now,
            total=total,
            errors=errors,
            error_rate=errors / total if total else 0.0,
            burn_rate=burn_rate(errors, total, slo_target),
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
        )
