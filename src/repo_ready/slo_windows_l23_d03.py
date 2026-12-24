"""Deterministic sliding time windows for SLO latency and error-budget tracking.

``SlidingWindowAggregator`` stores request events ordered by timestamp and
computes statistics for the standard SLO windows (5m, 1h, 6h). Each window
covers the half-open interval ``(now - size, now]``. Latency percentiles use
the exact nearest-rank method, and the burn rate expresses how fast the error
budget is consumed: ``error_rate / (1 - slo_target)``. A burn rate of 1.0
spends the budget exactly over the SLO period.

``LatenessGate`` tracks the stream watermark (the newest timestamp seen) and
admits out-of-order events only while they are within the lateness horizon.

Windows without traffic report zero errors, a burn rate of 0.0 and ``None``
percentiles instead of dividing by zero.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
MAX_WINDOW_S = max(WINDOWS.values())
PERCENTILES = (50, 95, 99)


def nearest_rank_percentile(sorted_values: list[float], pct: float) -> float | None:
    """Return the nearest-rank percentile of already sorted values, or None if empty."""
    if not 0 < pct <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {pct}")
    if not sorted_values:
        return None
    rank = math.ceil(pct / 100 * len(sorted_values))
    return sorted_values[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return the error-budget burn rate; 0.0 when there was no traffic."""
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


@dataclass(frozen=True, order=True)
class Event:
    timestamp: float
    latency_ms: float
    is_error: bool


class LatenessGate:
    """Admit events no older than ``watermark - lateness_s``."""

    def __init__(self, lateness_s: float) -> None:
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be non-negative, got {lateness_s}")
        self.lateness_s = lateness_s
        self.watermark: float | None = None

    def admit(self, timestamp: float) -> bool:
        if self.watermark is None or timestamp > self.watermark:
            self.watermark = timestamp
            return True
        return timestamp >= self.watermark - self.lateness_s


class SlidingWindowAggregator:
    """Timestamp-ordered event store answering per-window SLO statistics."""

    def __init__(self) -> None:
        self._events: list[Event] = []

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> None:
        # insort keeps out-of-order arrivals sorted, so results never depend
        # on arrival order.
        bisect.insort(self._events, Event(timestamp, latency_ms, is_error))

    def prune(self, now: float) -> None:
        """Drop events that fall outside the largest window ending at ``now``."""
        cutoff = bisect.bisect_right(self._events, now - MAX_WINDOW_S, key=_timestamp)
        del self._events[:cutoff]

    def stats(self, window: str, now: float, slo_target: float) -> WindowStats:
        size = WINDOWS[window]
        lo = bisect.bisect_right(self._events, now - size, key=_timestamp)
        hi = bisect.bisect_right(self._events, now, key=_timestamp)
        selected = self._events[lo:hi]
        total = len(selected)
        errors = sum(1 for event in selected if event.is_error)
        latencies = sorted(event.latency_ms for event in selected)
        p50, p95, p99 = (nearest_rank_percentile(latencies, pct) for pct in PERCENTILES)
        return WindowStats(
            window=window,
            total=total,
            errors=errors,
            error_rate=errors / total if total else 0.0,
            burn_rate=burn_rate(errors, total, slo_target),
            p50=p50,
            p95=p95,
            p99=p99,
        )

    def all_stats(self, now: float, slo_target: float) -> dict[str, WindowStats]:
        return {window: self.stats(window, now, slo_target) for window in WINDOWS}


def _timestamp(event: Event) -> float:
    return event.timestamp
