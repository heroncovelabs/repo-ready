"""Exact latency percentile summaries from raw millisecond samples.

Percentiles use the nearest-rank method: the pXX value is the smallest sample
such that at least XX percent of all samples are less than or equal to it.  The
result is always an observed sample, never an interpolation, and is independent
of input ordering.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

PERCENTILES: tuple[int, ...] = (50, 90, 95, 99)


@dataclass(frozen=True)
class LatencySummary:
    """Exact latency statistics, in milliseconds."""

    count: int
    p50: float
    p90: float
    p95: float
    p99: float
    max: float

    def to_dict(self) -> dict[str, float | int]:
        """Return a plain dictionary with stable key order."""
        return {
            "count": self.count,
            "p50": self.p50,
            "p90": self.p90,
            "p95": self.p95,
            "p99": self.p99,
            "max": self.max,
        }


def _validate(samples: Iterable[float]) -> list[float]:
    values: list[float] = []
    for item in samples:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("samples must be real numbers")
        if not math.isfinite(item):
            raise ValueError("samples must be finite")
        if item < 0:
            raise ValueError("samples must be non-negative")
        values.append(item)
    if not values:
        raise ValueError("samples must not be empty")
    return values


def _rank(ordered: list[float], pct: float) -> float:
    rank = math.ceil(pct * len(ordered) / 100)
    return ordered[max(rank, 1) - 1]


def percentile(samples: Iterable[float], pct: float) -> float:
    """Return the exact nearest-rank percentile ``pct`` (0 < pct <= 100)."""
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        raise ValueError("percentile must be a real number")
    if not math.isfinite(pct) or pct <= 0 or pct > 100:
        raise ValueError("percentile must be in (0, 100]")
    return _rank(sorted(_validate(samples)), pct)


def summarize_latencies(samples: Iterable[float]) -> LatencySummary:
    """Compute p50, p90, p95, p99 and max from raw millisecond samples."""
    ordered = sorted(_validate(samples))
    p50, p90, p95, p99 = (_rank(ordered, p) for p in PERCENTILES)
    return LatencySummary(
        count=len(ordered),
        p50=p50,
        p90=p90,
        p95=p95,
        p99=p99,
        max=ordered[-1],
    )
