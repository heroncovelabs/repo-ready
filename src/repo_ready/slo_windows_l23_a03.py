"""Deterministic sliding time-window aggregation for SLO tracking.

``SlidingWindowAggregator`` keeps request samples ordered by timestamp and
reports, for every configured window (5m, 1h and 6h by default), the request
and error counts, exact nearest-rank p50/p95/p99 latencies and the
error-budget burn rate.  A window evaluated at ``now`` covers the half-open
interval ``(now - span, now]``.  Samples may be added out of order; ordering
is restored on insertion so results never depend on arrival order.

Windows without traffic report zero counts, a zero burn rate and ``None``
percentiles instead of dividing by zero.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

WINDOWS: tuple[tuple[str, float], ...] = (("5m", 300.0), ("1h", 3600.0), ("6h", 21600.0))
PERCENTILES: tuple[int, ...] = (50, 95, 99)


@dataclass(frozen=True)
class WindowStats:
    """Aggregated request statistics for one sliding window."""

    window: str
    window_s: float
    requests: int
    errors: int
    error_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    burn_rate: float


def nearest_rank(sorted_values: Sequence[float], percentile: int) -> float | None:
    """Return the exact nearest-rank ``percentile`` of ``sorted_values``.

    The rank is ``ceil(percentile * n / 100)`` computed in integer arithmetic,
    so the result is always an observed value.  Empty input yields ``None``.
    """
    if isinstance(percentile, bool) or not isinstance(percentile, int):
        raise TypeError("percentile must be an integer")
    if not 1 <= percentile <= 100:
        raise ValueError("percentile must be between 1 and 100")
    if not sorted_values:
        return None
    rank = -(-percentile * len(sorted_values) // 100)
    return sorted_values[rank - 1]


def burn_rate(errors: int, requests: int, slo_target: float) -> float:
    """Return how fast the error budget is consumed (1.0 == exactly on budget).

    The ratio is computed with exact fractions so values such as a 1.44% error
    rate against a 99.9% target yield exactly ``14.4``.  Zero traffic burns
    nothing.
    """
    if not 0 < slo_target < 1:
        raise ValueError("slo_target must be strictly between 0 and 1")
    if requests <= 0:
        return 0.0
    budget = 1 - Fraction(str(slo_target))
    return float(Fraction(errors, requests) / budget)


def _timestamp(sample: tuple[float, float, bool]) -> float:
    return sample[0]


class SlidingWindowAggregator:
    """Timestamp-ordered request samples evaluated over fixed-span windows."""

    def __init__(self, windows: Sequence[tuple[str, float]] = WINDOWS) -> None:
        if not windows:
            raise ValueError("at least one window is required")
        if any(span <= 0 for _, span in windows):
            raise ValueError("window spans must be positive")
        self.windows = tuple(windows)
        self.horizon_s = max(span for _, span in self.windows)
        self._samples: list[tuple[float, float, bool]] = []

    def __len__(self) -> int:
        return len(self._samples)

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> None:
        """Insert one sample, keeping samples ordered by timestamp."""
        bisect.insort(self._samples, (timestamp, latency_ms, is_error))

    def prune(self, cutoff: float) -> None:
        """Drop samples at or before ``cutoff``; they can no longer be in range."""
        index = bisect.bisect_right(self._samples, cutoff, key=_timestamp)
        del self._samples[:index]

    def window_stats(self, now: float, slo_target: float) -> tuple[WindowStats, ...]:
        """Return statistics for every configured window ending at ``now``."""
        end = bisect.bisect_right(self._samples, now, key=_timestamp)
        stats = []
        for name, span in self.windows:
            start = bisect.bisect_right(self._samples, now - span, key=_timestamp)
            selected = self._samples[start:end]
            requests = len(selected)
            errors = sum(1 for _, _, is_error in selected if is_error)
            latencies = sorted(latency for _, latency, _ in selected)
            p50, p95, p99 = (nearest_rank(latencies, p) for p in PERCENTILES)
            stats.append(
                WindowStats(
                    window=name,
                    window_s=span,
                    requests=requests,
                    errors=errors,
                    error_rate=errors / requests if requests else 0.0,
                    p50_ms=p50,
                    p95_ms=p95,
                    p99_ms=p99,
                    burn_rate=burn_rate(errors, requests, slo_target),
                )
            )
        return tuple(stats)
