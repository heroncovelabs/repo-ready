"""Deterministic sliding time-window aggregation for SLO latency and error budgets.

Pure standard library.  A :class:`SlidingWindowAggregator` accepts request
events (timestamp in epoch seconds, latency in milliseconds and an error
flag) and answers, for each configured window (by default :data:`WINDOWS`:
``5m``, ``1h`` and ``6h``), how many requests and errors fell into the window
ending at an evaluation instant, the exact nearest-rank p50/p95/p99 latency
and the error-budget burn rate against an SLO target.

Windows are half-open intervals ``(now - size, now]``.  Events may arrive out
of order: an event is accepted as long as its timestamp is no older than the
highest timestamp seen so far (the *watermark*) minus the configured
``lateness_s`` horizon; older events are rejected and counted in
:attr:`SlidingWindowAggregator.late_dropped`.  A window without traffic has
``total == 0``, an error rate and burn rate of ``0.0`` and ``None``
percentiles, so no evaluation ever divides by zero.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "PERCENTILES",
    "WINDOWS",
    "Event",
    "SlidingWindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank_percentile",
]

#: Default windows, name -> size in seconds, in report order.
WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

#: Percentiles reported for every window.
PERCENTILES: tuple[int, ...] = (50, 95, 99)


def nearest_rank_percentile(values: Sequence[float], percentile: float) -> float | None:
    """Return the exact nearest-rank ``percentile`` of ``values``.

    The rank is ``ceil(percentile / 100 * n)`` (at least 1) over the sorted
    values, so the result is always one of the observed values.  Returns
    ``None`` for an empty sequence.  ``percentile`` must be in ``(0, 100]``.
    """

    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise TypeError("percentile must be a number")
    if not (0 < percentile <= 100):
        raise ValueError("percentile must be in (0, 100]")
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered) / 100))
    return ordered[min(rank, len(ordered)) - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return the error-budget burn rate of ``errors`` out of ``total``.

    The burn rate is the observed error rate divided by the error budget
    ``1 - slo_target``; ``1.0`` consumes the budget exactly over the SLO
    period.  Zero traffic burns nothing and returns ``0.0``.
    """

    _check_target(slo_target)
    if total <= 0:
        return 0.0
    return (errors / total) / (1.0 - slo_target)


def _check_target(slo_target: float) -> None:
    if isinstance(slo_target, bool) or not isinstance(slo_target, (int, float)):
        raise TypeError("slo_target must be a number")
    if not (0 < slo_target < 1):
        raise ValueError("slo_target must be in (0, 1)")


@dataclass(frozen=True)
class Event:
    """One request observation."""

    timestamp: float
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class WindowStats:
    """Aggregates for one window ending at ``end``."""

    window: str
    size_s: int
    end: float
    total: int
    errors: int
    error_rate: float
    burn_rate: float
    p50: float | None
    p95: float | None
    p99: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SlidingWindowAggregator:
    """Keep recent events and compute per-window statistics on demand."""

    def __init__(
        self,
        windows: Mapping[str, int] | None = None,
        *,
        slo_target: float = 0.999,
        lateness_s: float = 60.0,
    ) -> None:
        windows = dict(WINDOWS if windows is None else windows)
        if not windows:
            raise ValueError("at least one window is required")
        for name, size in windows.items():
            if not isinstance(name, str) or not name:
                raise ValueError("window names must be non-empty strings")
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise ValueError(f"window {name!r} must have a positive integer size")
        _check_target(slo_target)
        if isinstance(lateness_s, bool) or not isinstance(lateness_s, (int, float)):
            raise TypeError("lateness_s must be a number")
        if not math.isfinite(lateness_s) or lateness_s < 0:
            raise ValueError("lateness_s must be a finite, non-negative number")
        self.windows: dict[str, int] = windows
        self.slo_target = float(slo_target)
        self.lateness_s = float(lateness_s)
        self.watermark: float | None = None
        self.accepted = 0
        self.late_dropped = 0
        self._keys: list[tuple[float, int]] = []
        self._events: list[Event] = []
        self._seq = 0

    @property
    def max_window_s(self) -> int:
        return max(self.windows.values())

    def __len__(self) -> int:
        return len(self._events)

    def is_late(self, timestamp: float) -> bool:
        """Return whether ``timestamp`` falls outside the lateness horizon."""

        return self.watermark is not None and timestamp < self.watermark - self.lateness_s

    def add(self, event: Event) -> bool:
        """Insert ``event``; return ``False`` if it was dropped as too late."""

        ts = float(event.timestamp)
        if not math.isfinite(ts):
            raise ValueError("event timestamp must be finite")
        if self.is_late(ts):
            self.late_dropped += 1
            return False
        key = (ts, self._seq)
        self._seq += 1
        index = bisect.bisect_right(self._keys, key)
        self._keys.insert(index, key)
        self._events.insert(index, event)
        self.accepted += 1
        if self.watermark is None or ts > self.watermark:
            self.watermark = ts
            self._prune()
        return True

    def extend(self, events: Iterable[Event]) -> int:
        """Add every event; return how many were accepted."""

        return sum(1 for event in events if self.add(event))

    def _prune(self) -> None:
        assert self.watermark is not None
        horizon = self.watermark - self.max_window_s - self.lateness_s
        cut = bisect.bisect_right(self._keys, (horizon, math.inf))
        if cut:
            del self._keys[:cut]
            del self._events[:cut]

    def window_stats(self, now: float | None = None) -> list[WindowStats]:
        """Return stats for every window ending at ``now`` (default: watermark)."""

        if now is None:
            now = self.watermark if self.watermark is not None else 0.0
        now = float(now)
        upper = bisect.bisect_right(self._keys, (now, math.inf))
        result = []
        for name, size in self.windows.items():
            lower = bisect.bisect_right(self._keys, (now - size, math.inf))
            selected = self._events[lower:upper]
            total = len(selected)
            errors = sum(1 for event in selected if event.is_error)
            latencies = [event.latency_ms for event in selected]
            p50, p95, p99 = (nearest_rank_percentile(latencies, p) for p in PERCENTILES)
            result.append(
                WindowStats(
                    window=name,
                    size_s=size,
                    end=now,
                    total=total,
                    errors=errors,
                    error_rate=(errors / total) if total else 0.0,
                    burn_rate=burn_rate(errors, total, self.slo_target),
                    p50=p50,
                    p95=p95,
                    p99=p99,
                )
            )
        return result

    def stats_by_window(self, now: float | None = None) -> dict[str, WindowStats]:
        return {stats.window: stats for stats in self.window_stats(now)}
