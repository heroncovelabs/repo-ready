"""Deterministic sliding time-window aggregation for SLO tracking.

``SlidingWindowAggregator`` keeps latency/error samples ordered by timestamp
and reports per-window statistics for the standard ``5m``, ``1h`` and ``6h``
windows. A window of size ``s`` evaluated at time ``now`` covers the half-open
interval ``(now - s, now]``. Samples may arrive out of order; they are inserted
at their sorted position, and samples older than the largest window (relative
to the newest timestamp seen) are pruned so memory stays bounded.

Latency percentiles use the exact nearest-rank method: the ``p``-th percentile
of ``n`` sorted values is the value at 1-based rank ``ceil(p / 100 * n)``.
The rank and the burn rate are computed with rational arithmetic so results
do not depend on floating-point rounding.

The burn rate is the observed error rate divided by the error budget
``1 - slo_target``; a burn rate of ``1.0`` consumes the budget exactly over
the SLO period. Windows without traffic report zero errors, a zero burn rate
and no percentiles instead of dividing by zero.
"""

from __future__ import annotations

import math
from bisect import bisect_right, insort
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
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

    def to_dict(self) -> dict[str, object]:
        return {
            "window": self.window,
            "total": self.total,
            "errors": self.errors,
            "error_rate": self.error_rate,
            "burn_rate": self.burn_rate,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
        }


def nearest_rank(sorted_values: Sequence[float], percentile: float) -> float | None:
    """Return the nearest-rank percentile of ascending ``sorted_values``, or ``None`` if empty."""
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")
    if not sorted_values:
        return None
    rank = math.ceil(Fraction(str(percentile)) * len(sorted_values) / 100)
    return sorted_values[rank - 1]


def validate_slo_target(slo_target: float) -> Fraction:
    """Return ``slo_target`` as an exact fraction, rejecting values outside (0, 1)."""
    target = Fraction(str(slo_target))
    if not 0 < target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")
    return target


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget burns; ``0.0`` when there is no traffic."""
    budget = 1 - validate_slo_target(slo_target)
    if total == 0:
        return 0.0
    return float(Fraction(errors, total) / budget)


def _timestamp(sample: Sample) -> float:
    return sample.timestamp


class SlidingWindowAggregator:
    """Collects samples for one stream and reports sliding-window statistics."""

    def __init__(self, slo_target: float, windows: Mapping[str, int] = WINDOWS) -> None:
        validate_slo_target(slo_target)
        if not windows or any(size <= 0 for size in windows.values()):
            raise ValueError("windows must be non-empty with positive sizes")
        self.slo_target = slo_target
        self.windows = dict(windows)
        self.latest: float | None = None
        self._retention = max(self.windows.values())
        self._samples: list[Sample] = []

    def __len__(self) -> int:
        return len(self._samples)

    def add(self, sample: Sample) -> None:
        insort(self._samples, sample, key=_timestamp)
        if self.latest is None or sample.timestamp > self.latest:
            self.latest = sample.timestamp
        cut = bisect_right(self._samples, self.latest - self._retention, key=_timestamp)
        if cut:
            del self._samples[:cut]

    def window_stats(self, window: str, now: float) -> WindowStats:
        size = self.windows[window]
        lo = bisect_right(self._samples, now - size, key=_timestamp)
        hi = bisect_right(self._samples, now, key=_timestamp)
        selected = self._samples[lo:hi]
        total = len(selected)
        errors = sum(1 for sample in selected if sample.is_error)
        latencies = sorted(sample.latency_ms for sample in selected)
        p50, p95, p99 = (nearest_rank(latencies, p) for p in PERCENTILES)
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

    def snapshot(self, now: float) -> dict[str, WindowStats]:
        """Return statistics for every configured window, ordered from shortest to longest."""
        ordered = sorted(self.windows, key=lambda name: (self.windows[name], name))
        return {name: self.window_stats(name, now) for name in ordered}
