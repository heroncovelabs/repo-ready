"""Sliding time-window latency and error-budget aggregation.

Pure standard library.  :class:`SlidingWindows` keeps request events
(``timestamp`` in seconds, ``latency_ms`` and an ``error`` flag) and answers
for each named window (``5m``, ``1h``, ``6h`` by default) with exact
nearest-rank p50/p95/p99 latencies, the error count and the error-budget
burn rate.

- A window ending at ``now`` covers the half-open interval ``(now - w, now]``.
- Events may arrive out of order.  An event is accepted when its timestamp is
  no earlier than ``watermark - lateness_seconds``, where ``watermark`` is the
  newest timestamp seen so far; older events are rejected and counted in
  :attr:`SlidingWindows.late_dropped`.
- A window with no traffic reports zero totals, ``None`` percentiles and a
  zero burn rate instead of dividing by zero.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "WINDOW_SECONDS",
    "WindowStats",
    "SlidingWindows",
    "burn_rate",
    "nearest_rank",
]

#: Default windows, name -> length in seconds.
WINDOW_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

_INF = float("inf")


@dataclass(frozen=True)
class WindowStats:
    """Aggregates of one window; percentiles are ``None`` when it is empty."""

    window: str
    total: int
    errors: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    error_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "window": self.window,
            "total": self.total,
            "errors": self.errors,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "error_rate": self.error_rate,
        }


def nearest_rank(sorted_values: list[float], percentile: float) -> float | None:
    """Return the nearest-rank ``percentile`` of already sorted values.

    The rank is ``ceil(percentile * n / 100)`` clamped to ``[1, n]``.  An
    empty list gives ``None``.

    Raises:
        ValueError: When ``percentile`` is not in ``(0, 100]``.
    """
    if not _is_finite(percentile) or not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    count = len(sorted_values)
    if count == 0:
        return None
    rank = min(count, max(1, math.ceil(percentile * count / 100)))
    return sorted_values[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return the error-budget burn rate ``(errors / total) / (1 - slo_target)``.

    A burn rate of 1 consumes the budget exactly over the SLO period.  Zero
    traffic gives ``0.0``.

    Raises:
        ValueError: When ``slo_target`` is not in ``(0, 1)``, or the counts are
            negative or ``errors`` exceeds ``total``.
    """
    if not _is_finite(slo_target) or not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
    if total < 0 or errors < 0:
        raise ValueError("error and total counts must not be negative")
    if errors > total:
        raise ValueError("errors must not exceed total")
    if total == 0:
        return 0.0
    return (errors / total) / (1 - slo_target)


def _is_finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class SlidingWindows:
    """Event store answering per-window statistics with a lateness horizon."""

    def __init__(
        self,
        lateness_seconds: float = 0.0,
        windows: Mapping[str, int] | None = None,
    ) -> None:
        if not _is_finite(lateness_seconds) or lateness_seconds < 0:
            raise ValueError(f"lateness_seconds must be a finite number >= 0, got {lateness_seconds!r}")
        windows = dict(WINDOW_SECONDS if windows is None else windows)
        if not windows:
            raise ValueError("at least one window is required")
        for name, seconds in windows.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("window names must be non-empty strings")
            if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
                raise ValueError(f"window {name!r} must be a positive integer number of seconds")
        self._lateness = float(lateness_seconds)
        self._windows = windows
        self._retention = max(windows.values()) + self._lateness
        # Sorted tuples of (timestamp, sequence, latency_ms, error).
        self._events: list[tuple[float, int, float, bool]] = []
        self._sequence = 0
        self._watermark: float | None = None
        self.accepted = 0
        self.late_dropped = 0

    @property
    def windows(self) -> dict[str, int]:
        return dict(self._windows)

    @property
    def watermark(self) -> float | None:
        """The newest event timestamp seen, or ``None`` before any event."""
        return self._watermark

    def add(self, timestamp: float, latency_ms: float, error: bool) -> bool:
        """Record one event; return ``False`` when it is too late to accept.

        Raises:
            ValueError: When ``timestamp`` or ``latency_ms`` is not a finite
                number, or ``latency_ms`` is negative.
        """
        if not _is_finite(timestamp):
            raise ValueError(f"timestamp must be a finite number, got {timestamp!r}")
        if not _is_finite(latency_ms) or latency_ms < 0:
            raise ValueError(f"latency_ms must be a finite number >= 0, got {latency_ms!r}")
        timestamp = float(timestamp)
        if self._watermark is not None and timestamp < self._watermark - self._lateness:
            self.late_dropped += 1
            return False
        self._sequence += 1
        bisect.insort(self._events, (timestamp, self._sequence, float(latency_ms), bool(error)))
        self.accepted += 1
        if self._watermark is None or timestamp > self._watermark:
            self._watermark = timestamp
        cutoff = self._watermark - self._retention
        del self._events[: bisect.bisect_left(self._events, (cutoff,))]
        return True

    def _slice(self, name: str, now: float) -> list[tuple[float, int, float, bool]]:
        if name not in self._windows:
            raise KeyError(f"unknown window {name!r}")
        start = now - self._windows[name]
        lo = bisect.bisect_right(self._events, (start, _INF))
        hi = bisect.bisect_right(self._events, (now, _INF))
        return self._events[lo:hi]

    def stats(self, name: str, now: float | None = None) -> WindowStats:
        """Return the statistics of window ``name`` ending at ``now``.

        ``now`` defaults to the watermark; with no events it is ``0.0``.

        Raises:
            KeyError: When ``name`` is not a configured window.
            ValueError: When ``now`` is not a finite number.
        """
        if now is None:
            now = self._watermark if self._watermark is not None else 0.0
        if not _is_finite(now):
            raise ValueError(f"now must be a finite number, got {now!r}")
        events = self._slice(name, float(now))
        latencies = sorted(event[2] for event in events)
        errors = sum(1 for event in events if event[3])
        total = len(events)
        return WindowStats(
            window=name,
            total=total,
            errors=errors,
            p50_ms=nearest_rank(latencies, 50),
            p95_ms=nearest_rank(latencies, 95),
            p99_ms=nearest_rank(latencies, 99),
            error_rate=(errors / total) if total else 0.0,
        )

    def burn(self, name: str, slo_target: float, now: float | None = None) -> float:
        """Return the error-budget burn rate of window ``name``."""
        stats = self.stats(name, now)
        return burn_rate(stats.errors, stats.total, slo_target)
