"""Deterministic sliding time-window aggregation for SLO tracking.

``SlidingWindowAggregator`` keeps request events for the longest configured
window (5m, 1h and 6h by default) and summarises any window ending at a given
instant into a ``WindowStats``: request and error counts, error rate, exact
nearest-rank p50/p95/p99 latency, and the error-budget burn rate.

Events may arrive out of order. An event is accepted as long as its timestamp
is no older than ``lateness_s`` seconds behind the newest timestamp seen so far
(the watermark); older events are rejected and counted as late. Windows are
half-open intervals ``(now - length, now]`` and windows with no traffic report
zero rates and ``None`` percentiles instead of dividing by zero.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
PERCENTILES: tuple[int, ...] = (50, 95, 99)
DEFAULT_LATENESS_S = 60.0


def nearest_rank_percentile(sorted_values: list[float], percentile: float) -> float | None:
    """Return the nearest-rank percentile of already sorted values.

    The rank is ``ceil(percentile / 100 * n)`` (at least 1), so the result is
    always an observed value. Returns ``None`` for an empty list.
    """
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")
    if not sorted_values:
        return None
    rank = max(1, math.ceil(percentile / 100 * len(sorted_values)))
    return sorted_values[rank - 1]


def burn_rate(error_rate: float, slo_target: float) -> float:
    """Return how fast the error budget is consumed (1.0 means exactly on budget)."""
    if not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")
    return error_rate / (1 - slo_target)


@dataclass(frozen=True)
class Event:
    timestamp: float
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class WindowStats:
    window: str
    start: float
    end: float
    requests: int
    errors: int
    error_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    burn_rate: float


class SlidingWindowAggregator:
    """Holds events for the longest window and summarises each window on demand."""

    def __init__(
        self,
        slo_target: float,
        lateness_s: float = DEFAULT_LATENESS_S,
        windows: dict[str, int] | None = None,
    ) -> None:
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be >= 0, got {lateness_s}")
        burn_rate(0.0, slo_target)  # validates the target early
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.windows = dict(windows if windows is not None else WINDOWS)
        self._retention_s = max(self.windows.values())
        # Sorted by (timestamp, arrival sequence) so ties stay deterministic.
        self._events: list[tuple[float, int, float, bool]] = []
        self._sequence = 0
        self.watermark: float | None = None
        self.accepted = 0
        self.late = 0

    def add(self, event: Event) -> bool:
        """Record an event; return ``False`` if it is beyond the lateness horizon."""
        if self.watermark is not None and event.timestamp < self.watermark - self.lateness_s:
            self.late += 1
            return False
        bisect.insort(
            self._events,
            (event.timestamp, self._sequence, event.latency_ms, event.is_error),
        )
        self._sequence += 1
        self.accepted += 1
        if self.watermark is None or event.timestamp > self.watermark:
            self.watermark = event.timestamp
            self._evict()
        return True

    def _evict(self) -> None:
        assert self.watermark is not None
        # Anything at or before this point is outside every window ending at
        # the watermark, and later events can only move the watermark forward.
        cutoff = self.watermark - self._retention_s - self.lateness_s
        index = bisect.bisect_right(self._events, (cutoff, math.inf))
        del self._events[:index]

    def stats(self, window: str, now: float | None = None) -> WindowStats:
        """Summarise the window ``(now - length, now]``; ``now`` defaults to the watermark."""
        length = self.windows[window]
        end = now if now is not None else (self.watermark or 0.0)
        start = end - length
        low = bisect.bisect_right(self._events, (start, math.inf))
        high = bisect.bisect_right(self._events, (end, math.inf))
        selected = self._events[low:high]
        requests = len(selected)
        errors = sum(1 for item in selected if item[3])
        latencies = sorted(item[2] for item in selected)
        error_rate = errors / requests if requests else 0.0
        p50, p95, p99 = (nearest_rank_percentile(latencies, p) for p in PERCENTILES)
        return WindowStats(
            window=window,
            start=start,
            end=end,
            requests=requests,
            errors=errors,
            error_rate=error_rate,
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
            burn_rate=burn_rate(error_rate, self.slo_target),
        )

    def snapshot(self, now: float | None = None) -> dict[str, WindowStats]:
        """Return stats for every configured window, shortest first."""
        ordered = sorted(self.windows, key=lambda name: (self.windows[name], name))
        return {name: self.stats(name, now) for name in ordered}
