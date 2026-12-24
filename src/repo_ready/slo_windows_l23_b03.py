"""Deterministic sliding time windows for SLO latency and error-budget tracking.

``SlidingWindowAggregator`` keeps the events of one stream (for example one
service route) ordered by timestamp, so events that arrive slightly out of
order are slotted into place. ``stats`` summarises the events inside a
half-open window ``(now - size, now]``:

- request and error counts and the error rate;
- exact nearest-rank p50/p95/p99 latency (no interpolation or sketching);
- the error-budget burn rate, i.e. the observed error rate divided by the
  error budget ``1 - slo_target``.

Windows without traffic report zero counts, a zero burn rate and ``None``
percentiles instead of dividing by zero.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
MAX_WINDOW_S = max(WINDOWS.values())
PERCENTILES: tuple[int, ...] = (50, 95, 99)


def nearest_rank_percentile(values: list[float], percentile: float) -> float | None:
    """Return the nearest-rank percentile of ``values``, or ``None`` if empty."""
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(percentile / 100 * len(ordered))
    return ordered[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget is consumed; 1.0 means exactly on budget."""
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
        return {
            "window": self.window,
            "total": self.total,
            "errors": self.errors,
            "error_rate": round(self.error_rate, 6),
            "burn_rate": round(self.burn_rate, 4),
            "p50": self.p50,
            "p95": self.p95,
            "p99": self.p99,
        }


class SlidingWindowAggregator:
    """Timestamp-ordered event buffer answering per-window SLO statistics."""

    def __init__(self) -> None:
        # (timestamp, arrival sequence, latency_ms, is_error); the sequence
        # keeps ordering deterministic for events sharing a timestamp.
        self._events: list[tuple[float, int, float, bool]] = []
        self._sequence = 0

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> None:
        bisect.insort(self._events, (timestamp, self._sequence, latency_ms, is_error))
        self._sequence += 1

    def evict_through(self, cutoff: float) -> None:
        """Drop every event with a timestamp at or before ``cutoff``."""
        index = bisect.bisect_right(self._events, cutoff, key=lambda event: event[0])
        del self._events[:index]

    def stats(self, window: str, now: float, slo_target: float) -> WindowStats:
        size = WINDOWS[window]
        start = bisect.bisect_right(self._events, now - size, key=lambda event: event[0])
        end = bisect.bisect_right(self._events, now, key=lambda event: event[0])
        selected = self._events[start:end]
        total = len(selected)
        errors = sum(1 for event in selected if event[3])
        latencies = [event[2] for event in selected]
        p50, p95, p99 = (nearest_rank_percentile(latencies, p) for p in PERCENTILES)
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
