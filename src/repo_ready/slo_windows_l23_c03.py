"""Deterministic sliding time windows with percentile and burn-rate maths.

Pure standard library.  A :class:`SlidingWindowAggregator` holds the events
of one stream (for example one service and route) and answers, for each of
the windows in :data:`WINDOWS` (``5m``, ``1h`` and ``6h``), how many requests
and errors fell into the window, the exact nearest-rank p50/p95/p99 latency
and the error-budget burn rate.

A window named ``w`` of ``s`` seconds evaluated at time ``now`` covers the
half-open interval ``(now - s, now]``.  ``now`` defaults to the newest event
timestamp seen, so results depend only on the events, never on the wall
clock.

Events may arrive out of order.  An event is accepted while its timestamp is
no older than ``max_seen - lateness_s``; older events are counted in
:attr:`SlidingWindowAggregator.late_events` and otherwise dropped.  Events
that can no longer fall into any window are pruned so memory stays bounded.

Windows without traffic report zero counts, ``None`` percentiles and a burn
rate of ``0.0``: no division by zero can occur.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_LATENESS_S",
    "DEFAULT_SLO_TARGET",
    "PERCENTILES",
    "WINDOWS",
    "SlidingWindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank_percentile",
]

#: Window name -> length in seconds, in report order.
WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

#: Percentiles reported for every window.
PERCENTILES: tuple[int, ...] = (50, 95, 99)

DEFAULT_SLO_TARGET = 0.999
DEFAULT_LATENESS_S = 60.0


def nearest_rank_percentile(values: Any, percentile: float) -> float | None:
    """Return the exact nearest-rank ``percentile`` of ``values``.

    The rank is ``ceil(percentile / 100 * n)`` (at least 1) into the sorted
    values.  An empty input yields ``None``.
    """
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise TypeError("percentile must be a number")
    if not math.isfinite(percentile) or not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    ordered = sorted(values)
    if not ordered:
        return None
    rank = max(1, math.ceil(percentile / 100.0 * len(ordered)))
    return ordered[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget burns: error rate / allowed error rate.

    A burn rate of ``1.0`` spends exactly the budget over the SLO period.  No
    traffic means no budget is spent, so ``0.0`` is returned.
    """
    _check_target(slo_target)
    if total < 0 or errors < 0 or errors > total:
        raise ValueError("need 0 <= errors <= total")
    if total == 0:
        return 0.0
    return (errors / total) / (1.0 - slo_target)


def _check_target(slo_target: float) -> None:
    if isinstance(slo_target, bool) or not isinstance(slo_target, (int, float)):
        raise TypeError("slo_target must be a number")
    if not math.isfinite(slo_target) or not 0 < slo_target < 1:
        raise ValueError("slo_target must be in (0, 1)")


@dataclass(frozen=True)
class WindowStats:
    """Aggregates of one window ending at ``end``."""

    window: str
    seconds: int
    end: float | None
    total: int
    errors: int
    error_rate: float
    burn_rate: float
    p50: float | None
    p95: float | None
    p99: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "seconds": self.seconds,
            "end": self.end,
            "total": self.total,
            "errors": self.errors,
            "error_rate": round(self.error_rate, 6),
            "burn_rate": round(self.burn_rate, 6),
            "p50": self.p50,
            "p95": self.p95,
            "p99": self.p99,
        }


class SlidingWindowAggregator:
    """Sliding-window aggregator for one stream of request events."""

    def __init__(
        self,
        slo_target: float = DEFAULT_SLO_TARGET,
        lateness_s: float = DEFAULT_LATENESS_S,
    ) -> None:
        _check_target(slo_target)
        if isinstance(lateness_s, bool) or not isinstance(lateness_s, (int, float)):
            raise TypeError("lateness_s must be a number")
        if not math.isfinite(lateness_s) or lateness_s < 0:
            raise ValueError("lateness_s must be a finite non-negative number")
        self.slo_target = float(slo_target)
        self.lateness_s = float(lateness_s)
        self.max_ts: float | None = None
        self.late_events = 0
        self.accepted_events = 0
        # Sorted by (ts, seq); seq keeps equal timestamps in arrival order.
        self._events: list[tuple[float, int, float, bool]] = []
        self._seq = 0

    def __len__(self) -> int:
        return len(self._events)

    def add(self, ts: float, latency_ms: float, is_error: bool) -> bool:
        """Record one event; return ``False`` when it is beyond the lateness horizon."""
        ts = float(ts)
        if not math.isfinite(ts):
            raise ValueError("ts must be finite")
        if self.max_ts is not None and ts < self.max_ts - self.lateness_s:
            self.late_events += 1
            return False
        bisect.insort(self._events, (ts, self._seq, float(latency_ms), bool(is_error)))
        self._seq += 1
        self.accepted_events += 1
        if self.max_ts is None or ts > self.max_ts:
            self.max_ts = ts
            self._prune()
        return True

    def _prune(self) -> None:
        assert self.max_ts is not None
        horizon = self.max_ts - max(WINDOWS.values()) - self.lateness_s
        cut = bisect.bisect_right(self._events, (horizon, math.inf))
        if cut:
            del self._events[:cut]

    def stats(self, window: str, now: float | None = None) -> WindowStats:
        """Return the aggregates of ``window`` over ``(now - seconds, now]``."""
        if window not in WINDOWS:
            raise KeyError(f"unknown window {window!r}")
        seconds = WINDOWS[window]
        end = self.max_ts if now is None else float(now)
        if end is None:
            selected: list[tuple[float, int, float, bool]] = []
        else:
            lo = bisect.bisect_right(self._events, (end - seconds, math.inf))
            hi = bisect.bisect_right(self._events, (end, math.inf))
            selected = self._events[lo:hi]
        total = len(selected)
        errors = sum(1 for event in selected if event[3])
        latencies = [event[2] for event in selected]
        return WindowStats(
            window=window,
            seconds=seconds,
            end=end,
            total=total,
            errors=errors,
            error_rate=errors / total if total else 0.0,
            burn_rate=burn_rate(errors, total, self.slo_target),
            p50=nearest_rank_percentile(latencies, 50),
            p95=nearest_rank_percentile(latencies, 95),
            p99=nearest_rank_percentile(latencies, 99),
        )

    def all_stats(self, now: float | None = None) -> dict[str, WindowStats]:
        """Return :meth:`stats` for every window in :data:`WINDOWS` order."""
        return {name: self.stats(name, now) for name in WINDOWS}
