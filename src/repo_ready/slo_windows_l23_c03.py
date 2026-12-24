"""Deterministic sliding time-window aggregation for SLO tracking.

``SlidingWindowAggregator`` stores ``(timestamp, latency_ms, is_error)``
events in timestamp order, so out-of-order arrivals are placed where they
belong instead of being appended. ``stats`` summarises one of the named
windows (``5m``, ``1h``, ``6h``) ending at a given evaluation time: request
and error counts, error rate, error-budget burn rate and exact nearest-rank
p50/p95/p99 latencies. A window covers ``(now - size, now]``.

Windows without traffic report zero counts, a zero burn rate and ``None``
percentiles rather than raising ``ZeroDivisionError``.
"""

from __future__ import annotations

import math
from bisect import bisect_right, insort
from dataclasses import dataclass

WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
MAX_WINDOW_S = max(WINDOWS.values())
PERCENTILES: tuple[int, ...] = (50, 95, 99)


def nearest_rank_percentile(values: list[float], pct: float) -> float | None:
    """Return the exact nearest-rank percentile of ``values``, or ``None`` if empty.

    The nearest-rank method picks the smallest value such that at least
    ``pct`` percent of the samples are less than or equal to it; it never
    interpolates, so the result is always one of the observed values.
    """
    if not 0 < pct <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {pct}")
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget is consumed (1.0 means exactly on budget)."""
    if not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")
    if total == 0:
        return 0.0
    return (errors / total) / (1 - slo_target)


@dataclass(frozen=True)
class WindowStats:
    window: str
    total: int
    errors: int
    error_rate: float
    burn_rate: float
    p50: float | None
    p95: float | None
    p99: float | None

    def to_dict(self) -> dict[str, object]:
        def rounded(value: float | None) -> float | None:
            return None if value is None else round(value, 4)

        return {
            "window": self.window,
            "total": self.total,
            "errors": self.errors,
            "error_rate": rounded(self.error_rate),
            "burn_rate": rounded(self.burn_rate),
            "p50": rounded(self.p50),
            "p95": rounded(self.p95),
            "p99": rounded(self.p99),
        }


class SlidingWindowAggregator:
    """Timestamp-ordered event store answering per-window SLO statistics."""

    def __init__(self, slo_target: float) -> None:
        if not 0 < slo_target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")
        self.slo_target = slo_target
        self._events: list[tuple[float, float, bool]] = []

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> None:
        """Insert an event in timestamp order and drop events older than every window."""
        insort(self._events, (timestamp, latency_ms, is_error))
        newest = self._events[-1][0]
        stale = bisect_right(self._events, newest - MAX_WINDOW_S, key=_timestamp)
        del self._events[:stale]

    def stats(self, window: str, now: float) -> WindowStats:
        """Summarise events with ``now - size < timestamp <= now``."""
        if window not in WINDOWS:
            raise ValueError(f"unknown window {window!r}; expected one of {sorted(WINDOWS)}")
        start = bisect_right(self._events, now - WINDOWS[window], key=_timestamp)
        end = bisect_right(self._events, now, key=_timestamp)
        selected = self._events[start:end]
        latencies = [latency for _, latency, _ in selected]
        total = len(selected)
        errors = sum(1 for _, _, is_error in selected if is_error)
        p50, p95, p99 = (nearest_rank_percentile(latencies, pct) for pct in PERCENTILES)
        return WindowStats(
            window=window,
            total=total,
            errors=errors,
            error_rate=errors / total if total else 0.0,
            burn_rate=burn_rate(errors, total, self.slo_target),
            p50=p50,
            p95=p95,
            p99=p99,
        )


def _timestamp(event: tuple[float, float, bool]) -> float:
    return event[0]
