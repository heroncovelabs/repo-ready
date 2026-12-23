"""Deterministic sliding-window latency and error-budget aggregation.

Pure standard library.  :class:`SlidingWindowSeries` holds request events
``(timestamp, latency_ms, is_error)`` and answers, for each of the fixed
windows in :data:`WINDOW_SECONDS` (5m, 1h, 6h), a :class:`WindowSummary` with:

- exact nearest-rank p50/p95/p99 latency (see :func:`nearest_rank`);
- the error count and error rate;
- the error-budget burn rate, ``error_rate / (1 - slo_target)``.

A window ending at ``now`` covers the half-open interval
``(now - window_seconds, now]``.  When ``now`` is not given, the newest
accepted timestamp (the watermark) is used.

Out-of-order events are accepted while their timestamp is no older than
``watermark - lateness_seconds``; older events are rejected and counted as
late.  A window without traffic reports zero error rate and burn rate, and
``None`` percentiles; it never divides by zero.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "LONGEST_WINDOW_SECONDS",
    "WINDOW_NAMES",
    "WINDOW_SECONDS",
    "SlidingWindowSeries",
    "WindowSummary",
    "burn_rate",
    "error_budget",
    "nearest_rank",
]

#: Fixed sliding windows, in report order.
WINDOW_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
WINDOW_NAMES: tuple[str, ...] = tuple(WINDOW_SECONDS)
LONGEST_WINDOW_SECONDS: int = max(WINDOW_SECONDS.values())


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return number


def error_budget(slo_target: float) -> float:
    """Return the allowed error fraction ``1 - slo_target``.

    ``slo_target`` must be strictly between 0 and 1.
    """
    target = _finite_number(slo_target, "slo_target")
    if not 0.0 < target < 1.0:
        raise ValueError(f"slo_target must be strictly between 0 and 1, got {slo_target!r}")
    return 1.0 - target


def burn_rate(error_count: int, total: int, slo_target: float) -> float:
    """Return ``error_rate / error_budget`` for a window.

    An empty window (``total == 0``) has a burn rate of ``0.0``.
    """
    if isinstance(error_count, bool) or not isinstance(error_count, int):
        raise ValueError(f"error_count must be an int, got {error_count!r}")
    if isinstance(total, bool) or not isinstance(total, int):
        raise ValueError(f"total must be an int, got {total!r}")
    if total < 0 or error_count < 0 or error_count > total:
        raise ValueError(f"need 0 <= error_count <= total, got {error_count} of {total}")
    budget = error_budget(slo_target)
    if total == 0:
        return 0.0
    return (error_count / total) / budget


def nearest_rank(sorted_values: list[float] | tuple[float, ...], percentile: float) -> float | None:
    """Return the nearest-rank percentile of ``sorted_values``.

    ``sorted_values`` must already be sorted ascending.  The rank is
    ``ceil(percentile * n / 100)`` computed exactly, and the value at that
    1-based rank is returned.  An empty input returns ``None``.  ``percentile``
    must be a finite number in ``(0, 100]``.
    """
    value = _finite_number(percentile, "percentile")
    if not 0.0 < value <= 100.0:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    n = len(sorted_values)
    if n == 0:
        return None
    rank = math.ceil(Fraction(value) * n / 100)
    rank = max(1, min(n, rank))
    return float(sorted_values[rank - 1])


@dataclass(frozen=True)
class WindowSummary:
    """Aggregate of one window.  Percentiles are ``None`` when the window is empty."""

    window: str
    count: int
    error_count: int
    error_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    burn_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SlidingWindowSeries:
    """Time-ordered event store answering fixed-window summaries.

    ``slo_target`` is the availability objective (for example ``0.999``).
    ``lateness_seconds`` is how far behind the watermark an event may arrive
    and still be accepted.
    """

    def __init__(self, slo_target: float = 0.999, lateness_seconds: float = 0.0) -> None:
        error_budget(slo_target)  # validates the target
        self.slo_target = float(slo_target)
        lateness = _finite_number(lateness_seconds, "lateness_seconds")
        if lateness < 0.0:
            raise ValueError(f"lateness_seconds must be >= 0, got {lateness_seconds!r}")
        self.lateness_seconds = lateness
        # Kept sorted by (timestamp, latency_ms, is_error).
        self._events: list[tuple[float, float, bool]] = []
        self._watermark: float | None = None
        self.accepted_count = 0
        self.late_count = 0

    @property
    def watermark(self) -> float | None:
        """Newest accepted timestamp, or ``None`` before any event."""
        return self._watermark

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> bool:
        """Record one event.  Returns ``False`` if it is later than the lateness horizon."""
        ts = _finite_number(timestamp, "timestamp")
        latency = _finite_number(latency_ms, "latency_ms")
        if latency < 0.0:
            raise ValueError(f"latency_ms must be >= 0, got {latency_ms!r}")
        if not isinstance(is_error, bool):
            raise ValueError(f"is_error must be a bool, got {is_error!r}")
        if self._watermark is not None and ts < self._watermark - self.lateness_seconds:
            self.late_count += 1
            return False
        bisect.insort(self._events, (ts, latency, is_error))
        if self._watermark is None or ts > self._watermark:
            self._watermark = ts
        self._prune()
        self.accepted_count += 1
        return True

    def _prune(self) -> None:
        # Events at or before this cutoff lie outside every window.
        cutoff = self._watermark - LONGEST_WINDOW_SECONDS
        idx = bisect.bisect_right(self._events, (cutoff, math.inf, True))
        if idx:
            del self._events[:idx]

    def summary(self, window: str, now: float | None = None) -> WindowSummary:
        """Summarise ``window`` (one of :data:`WINDOW_NAMES`) ending at ``now``."""
        if window not in WINDOW_SECONDS:
            raise ValueError(f"unknown window {window!r}; expected one of {WINDOW_NAMES}")
        end = self._watermark if now is None else _finite_number(now, "now")
        if end is None:
            return WindowSummary(window, 0, 0, 0.0, None, None, None, 0.0)
        start = end - WINDOW_SECONDS[window]
        lo = bisect.bisect_right(self._events, (start, math.inf, True))
        hi = bisect.bisect_right(self._events, (end, math.inf, True))
        selected = self._events[lo:hi]
        count = len(selected)
        errors = sum(1 for _, _, is_error in selected if is_error)
        latencies = sorted(latency for _, latency, _ in selected)
        return WindowSummary(
            window=window,
            count=count,
            error_count=errors,
            error_rate=(errors / count) if count else 0.0,
            p50_ms=nearest_rank(latencies, 50),
            p95_ms=nearest_rank(latencies, 95),
            p99_ms=nearest_rank(latencies, 99),
            burn_rate=burn_rate(errors, count, self.slo_target),
        )

    def summaries(self, now: float | None = None) -> dict[str, WindowSummary]:
        """Summaries for every window in :data:`WINDOW_NAMES`, in that order."""
        return {name: self.summary(name, now) for name in WINDOW_NAMES}
