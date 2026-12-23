"""Deterministic sliding time-window aggregation for SLO tracking.

``SlidingWindowAggregator`` keeps latency/error samples ordered by timestamp
and reports, for each window in ``WINDOWS`` (5m, 1h, 6h), the request count,
error count, error rate, exact nearest-rank p50/p95/p99 latency and the
error-budget burn rate relative to an availability target.

A window ending at ``now`` covers the half-open interval ``(now - size, now]``.
Samples may arrive out of order; they are inserted in timestamp order so the
result never depends on arrival order. Windows without traffic report zero
counts, a zero burn rate and ``None`` percentiles instead of dividing by zero.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass

WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
MAX_WINDOW_S = max(WINDOWS.values())
PERCENTILES: tuple[int, ...] = (50, 95, 99)


@dataclass(frozen=True)
class Sample:
    timestamp: float
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class WindowStats:
    window: str
    total: int
    errors: int
    error_rate: float
    burn_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


def nearest_rank_percentile(values: Sequence[float], pct: float) -> float | None:
    """Return the nearest-rank percentile of ``values`` or ``None`` when empty.

    The rank is ``ceil(pct / 100 * n)`` (at least 1) into the sorted values, so
    the result is always an observed value.
    """
    if not 0 < pct <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {pct}")
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget is consumed (1.0 = exactly on budget)."""
    if not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")
    if total == 0:
        return 0.0
    return (errors / total) / (1 - slo_target)


class SlidingWindowAggregator:
    """Timestamp-ordered sample store answering per-window SLO statistics."""

    def __init__(self, slo_target: float) -> None:
        if not 0 < slo_target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")
        self.slo_target = slo_target
        self._timestamps: list[float] = []
        self._samples: list[Sample] = []

    def __len__(self) -> int:
        return len(self._samples)

    def add(self, sample: Sample) -> None:
        # bisect_right keeps equal timestamps in arrival order.
        index = bisect.bisect_right(self._timestamps, sample.timestamp)
        self._timestamps.insert(index, sample.timestamp)
        self._samples.insert(index, sample)

    def prune(self, now: float) -> None:
        """Drop samples that fall outside every window ending at ``now``."""
        cutoff = bisect.bisect_right(self._timestamps, now - MAX_WINDOW_S)
        del self._timestamps[:cutoff]
        del self._samples[:cutoff]

    def stats(self, window: str, now: float) -> WindowStats:
        if window not in WINDOWS:
            raise ValueError(f"unknown window {window!r}; expected one of {sorted(WINDOWS)}")
        start = bisect.bisect_right(self._timestamps, now - WINDOWS[window])
        end = bisect.bisect_right(self._timestamps, now)
        samples = self._samples[start:end]
        total = len(samples)
        errors = sum(1 for sample in samples if sample.is_error)
        latencies = [sample.latency_ms for sample in samples]
        p50, p95, p99 = (nearest_rank_percentile(latencies, pct) for pct in PERCENTILES)
        return WindowStats(
            window=window,
            total=total,
            errors=errors,
            error_rate=errors / total if total else 0.0,
            burn_rate=burn_rate(errors, total, self.slo_target),
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
        )

    def all_stats(self, now: float) -> dict[str, WindowStats]:
        return {window: self.stats(window, now) for window in WINDOWS}
