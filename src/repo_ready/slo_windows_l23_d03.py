"""Deterministic sliding time-window aggregation for SLO tracking.

``SlidingWindowAggregator`` stores request events ordered by timestamp and
answers questions about the trailing windows ending at an evaluation time
``now``. A window of ``size`` seconds covers the half-open interval
``(now - size, now]``. The standard windows are 5 minutes, 1 hour and 6 hours.

Latency percentiles use the exact nearest-rank method: the p-th percentile of
``n`` sorted values is the value at 1-based rank ``ceil(p / 100 * n)``. No
interpolation happens, so every reported percentile is an observed latency.

The burn rate is the observed error rate divided by the error budget
``1 - slo_target``: a burn rate of 1.0 spends the budget exactly over the SLO
period, 14.4 spends a 30-day budget in about two days. Windows without traffic
report zero errors, a zero burn rate and no percentiles instead of dividing by
zero.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from fractions import Fraction

WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
PERCENTILES: tuple[int, ...] = (50, 95, 99)


def nearest_rank_percentile(values: list[float], pct: int) -> float | None:
    """Return the exact nearest-rank ``pct`` percentile, or None when empty."""
    if not 0 < pct <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {pct}")
    if not values:
        return None
    ordered = sorted(values)
    # Integer ceiling of pct * n / 100 avoids floating point rank errors.
    rank = -(-pct * len(ordered) // 100)
    return ordered[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget is spent; 0.0 when there is no traffic."""
    validate_slo_target(slo_target)
    if total == 0:
        return 0.0
    # Exact rational arithmetic on the target's decimal form, so that e.g. a
    # 14.4% error rate against a 99% SLO is exactly 14.4 and meets a 14.4
    # threshold instead of falling short by a rounding error.
    budget = 1 - Fraction(repr(slo_target))
    return float(Fraction(errors, total) / budget)


def validate_slo_target(slo_target: float) -> None:
    if not 0.0 < slo_target < 1.0:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")


@dataclass(frozen=True)
class WindowStats:
    window: str
    requests: int
    errors: int
    error_rate: float
    burn_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "window": self.window,
            "requests": self.requests,
            "errors": self.errors,
            "error_rate": round(self.error_rate, 6),
            "burn_rate": round(self.burn_rate, 4),
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
        }


class SlidingWindowAggregator:
    """Timestamp-ordered event store answering trailing-window queries."""

    def __init__(self, slo_target: float, windows: dict[str, int] | None = None) -> None:
        validate_slo_target(slo_target)
        self.slo_target = slo_target
        self.windows = dict(WINDOWS if windows is None else windows)
        if not self.windows or any(size <= 0 for size in self.windows.values()):
            raise ValueError("windows must be a non-empty mapping of positive sizes")
        # (timestamp, latency_ms, is_error) tuples, kept sorted so that the
        # contents never depend on arrival order.
        self._events: list[tuple[float, float, bool]] = []

    def __len__(self) -> int:
        return len(self._events)

    @property
    def max_window_s(self) -> int:
        return max(self.windows.values())

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> None:
        bisect.insort(self._events, (timestamp, latency_ms, is_error))

    def evict(self, now: float) -> None:
        """Drop events that no window ending at ``now`` can contain any more."""
        cutoff = bisect.bisect_right(
            self._events, now - self.max_window_s, key=lambda event: event[0]
        )
        del self._events[:cutoff]

    def stats(self, window: str, now: float) -> WindowStats:
        size = self.windows[window]
        start = bisect.bisect_right(self._events, now - size, key=lambda event: event[0])
        end = bisect.bisect_right(self._events, now, key=lambda event: event[0])
        selected = self._events[start:end]
        latencies = [latency for _, latency, _ in selected]
        requests = len(selected)
        errors = sum(1 for _, _, is_error in selected if is_error)
        p50, p95, p99 = (nearest_rank_percentile(latencies, pct) for pct in PERCENTILES)
        return WindowStats(
            window=window,
            requests=requests,
            errors=errors,
            error_rate=errors / requests if requests else 0.0,
            burn_rate=burn_rate(errors, requests, self.slo_target),
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
        )

    def snapshot(self, now: float) -> dict[str, WindowStats]:
        return {window: self.stats(window, now) for window in self.windows}
