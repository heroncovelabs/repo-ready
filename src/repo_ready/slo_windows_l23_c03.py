"""Sliding time-window latency and error-budget aggregation for SLO tracking.

Pure standard library.  :class:`SlidingWindowAggregator` collects
``(timestamp, latency_ms, is_error)`` events and answers, for each window in
:data:`WINDOW_SECONDS` (5m, 1h, 6h), how many events fell inside the window,
the exact nearest-rank p50/p95/p99 latency, the error rate and the
error-budget burn rate against an SLO target.

- Windows are half-open: an event at time ``t`` belongs to the window ending
  at ``now`` when ``now - window < t <= now``.
- Events may arrive out of order.  An event is accepted when its timestamp is
  no older than ``latest - lateness_seconds``, where ``latest`` is the newest
  timestamp seen so far; older events are rejected and counted.
- A window with no traffic reports zero counts, ``None`` percentiles and a
  burn rate of ``0.0``; no division by zero occurs.
"""

from __future__ import annotations

import math
from bisect import insort
from dataclasses import dataclass
from typing import Any

__all__ = [
    "WINDOW_SECONDS",
    "WINDOW_NAMES",
    "WindowStats",
    "SlidingWindowAggregator",
    "burn_rate",
    "error_budget",
    "nearest_rank",
]

#: Window lengths in seconds, keyed by their display name.
WINDOW_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
WINDOW_NAMES: tuple[str, ...] = tuple(WINDOW_SECONDS)


def error_budget(slo_target: float) -> float:
    """Return the allowed error fraction ``1 - slo_target``.

    Raises:
        ValueError: When ``slo_target`` is not a finite number in ``(0, 1)``.
    """
    if isinstance(slo_target, bool) or not isinstance(slo_target, (int, float)):
        raise ValueError(f"slo_target must be a number, got {slo_target!r}")
    if not math.isfinite(slo_target) or not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
    return 1.0 - float(slo_target)


def burn_rate(error_rate: float, slo_target: float) -> float:
    """Return how many times faster than allowed the error budget burns.

    A burn rate of 1.0 consumes the budget exactly over the SLO period; 14.4
    consumes a 30-day budget in about two days.
    """
    if isinstance(error_rate, bool) or not isinstance(error_rate, (int, float)):
        raise ValueError(f"error_rate must be a number, got {error_rate!r}")
    if not math.isfinite(error_rate) or not 0 <= error_rate <= 1:
        raise ValueError(f"error_rate must be in [0, 1], got {error_rate!r}")
    return float(error_rate) / error_budget(slo_target)


def nearest_rank(sorted_values: list[float], percentile: float) -> float | None:
    """Return the nearest-rank percentile of already sorted values.

    The rank is ``ceil(percentile / 100 * n)`` clamped to ``[1, n]``.  Returns
    ``None`` for an empty list.

    Raises:
        ValueError: When ``percentile`` is outside ``(0, 100]``.
    """
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise ValueError(f"percentile must be a number, got {percentile!r}")
    if not math.isfinite(percentile) or not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    if not sorted_values:
        return None
    rank = math.ceil(percentile / 100.0 * len(sorted_values))
    rank = min(max(rank, 1), len(sorted_values))
    return sorted_values[rank - 1]


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics of one window ending at ``end``."""

    name: str
    window_seconds: int
    end: float
    count: int
    errors: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    error_rate: float
    burn_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "window_seconds": self.window_seconds,
            "end": self.end,
            "count": self.count,
            "errors": self.errors,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "error_rate": self.error_rate,
            "burn_rate": self.burn_rate,
        }


class SlidingWindowAggregator:
    """Collect events and report per-window SLO statistics.

    Args:
        slo_target: Availability objective in ``(0, 1)``, e.g. ``0.999``.
        lateness_seconds: How far behind the newest timestamp an event may
            arrive and still be accepted.  Must be a finite number ``>= 0``.

    Raises:
        ValueError: On an invalid ``slo_target`` or ``lateness_seconds``.
    """

    def __init__(self, slo_target: float = 0.999, lateness_seconds: float = 60.0) -> None:
        error_budget(slo_target)  # validates the target
        if isinstance(lateness_seconds, bool) or not isinstance(lateness_seconds, (int, float)):
            raise ValueError(f"lateness_seconds must be a number, got {lateness_seconds!r}")
        if not math.isfinite(lateness_seconds) or lateness_seconds < 0:
            raise ValueError(f"lateness_seconds must be >= 0, got {lateness_seconds!r}")
        self.slo_target = float(slo_target)
        self.lateness_seconds = float(lateness_seconds)
        self._events: list[tuple[float, float, bool]] = []
        self._latest: float | None = None
        self.accepted = 0
        self.rejected_late = 0

    @property
    def latest(self) -> float | None:
        """Newest event timestamp seen so far, or ``None`` when empty."""
        return self._latest

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> bool:
        """Record one event.  Return ``False`` when it is too late to accept.

        Raises:
            ValueError: When a field is not a finite number (``timestamp``,
                ``latency_ms`` must be ``>= 0``) or ``is_error`` is not a bool.
        """
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
            raise ValueError(f"timestamp must be a number, got {timestamp!r}")
        if not math.isfinite(timestamp):
            raise ValueError(f"timestamp must be finite, got {timestamp!r}")
        if isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float)):
            raise ValueError(f"latency_ms must be a number, got {latency_ms!r}")
        if not math.isfinite(latency_ms) or latency_ms < 0:
            raise ValueError(f"latency_ms must be >= 0, got {latency_ms!r}")
        if not isinstance(is_error, bool):
            raise ValueError(f"is_error must be a bool, got {is_error!r}")

        ts = float(timestamp)
        if self._latest is not None and ts < self._latest - self.lateness_seconds:
            self.rejected_late += 1
            return False
        insort(self._events, (ts, float(latency_ms), is_error))
        self.accepted += 1
        if self._latest is None or ts > self._latest:
            self._latest = ts
            self._prune()
        return True

    def _prune(self) -> None:
        """Drop events that no window ending at ``latest`` can still reach."""
        if self._latest is None:
            return
        horizon = self._latest - max(WINDOW_SECONDS.values())
        keep_from = 0
        while keep_from < len(self._events) and self._events[keep_from][0] <= horizon:
            keep_from += 1
        if keep_from:
            del self._events[:keep_from]

    def window(self, name: str, now: float | None = None) -> WindowStats:
        """Return the statistics of window ``name`` ending at ``now``.

        ``now`` defaults to the newest accepted timestamp; with no events and
        no ``now`` the window is empty and ``end`` is ``0.0``.

        Raises:
            ValueError: When ``name`` is not a known window or ``now`` is not
                a finite number.
        """
        if name not in WINDOW_SECONDS:
            raise ValueError(f"unknown window {name!r}; expected one of {', '.join(WINDOW_NAMES)}")
        if now is None:
            end = self._latest if self._latest is not None else 0.0
        else:
            if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
                raise ValueError(f"now must be a finite number, got {now!r}")
            end = float(now)
        seconds = WINDOW_SECONDS[name]
        start = end - seconds
        latencies: list[float] = []
        errors = 0
        for ts, latency, is_error in self._events:
            if ts <= start:
                continue
            if ts > end:
                break
            latencies.append(latency)
            if is_error:
                errors += 1
        latencies.sort()
        count = len(latencies)
        error_rate = errors / count if count else 0.0
        return WindowStats(
            name=name,
            window_seconds=seconds,
            end=end,
            count=count,
            errors=errors,
            p50_ms=nearest_rank(latencies, 50),
            p95_ms=nearest_rank(latencies, 95),
            p99_ms=nearest_rank(latencies, 99),
            error_rate=error_rate,
            burn_rate=burn_rate(error_rate, self.slo_target),
        )

    def windows(self, now: float | None = None) -> dict[str, WindowStats]:
        """Return the statistics of every window in :data:`WINDOW_NAMES`."""
        return {name: self.window(name, now) for name in WINDOW_NAMES}
