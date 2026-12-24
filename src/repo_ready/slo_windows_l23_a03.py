"""Deterministic sliding time windows for latency percentiles and burn rates.

Pure standard library.  :class:`SlidingWindowTracker` receives events as
``(timestamp, latency_ms, is_error)`` and keeps them sorted by timestamp so
out-of-order arrivals are placed correctly.  The watermark is the newest
timestamp seen; an event older than ``watermark - lateness_seconds`` is too
late and is dropped (and counted).  Events inside the lateness horizon are
accepted in any order.

:meth:`SlidingWindowTracker.snapshot` reports, for each window in
:data:`WINDOWS` (5m, 1h, 6h by default), the event count, error count, exact
nearest-rank p50/p95/p99 latency and the error-budget burn rate.  The window
ending at ``now`` covers the half-open interval ``(now - length, now]``.

Empty windows never divide by zero: their percentiles are ``None`` and their
burn rate is ``0.0``.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "WINDOWS",
    "SlidingWindowTracker",
    "WindowStats",
    "burn_rate",
    "nearest_rank",
]

#: Named windows in seconds, shortest first.
WINDOWS: tuple[tuple[str, int], ...] = (("5m", 300), ("1h", 3600), ("6h", 21600))


def nearest_rank(sorted_values: list[float], percentile: float) -> float | None:
    """Return the exact nearest-rank percentile of already sorted values.

    The rank is ``ceil(percentile / 100 * n)`` clamped to ``1..n``.  Returns
    ``None`` for an empty list.

    Raises:
        ValueError: When ``percentile`` is outside ``(0, 100]``.
    """
    if not (isinstance(percentile, (int, float)) and 0 < percentile <= 100):
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    n = len(sorted_values)
    if n == 0:
        return None
    rank = min(n, max(1, math.ceil(percentile / 100 * n)))
    return sorted_values[rank - 1]


def burn_rate(bad: int, total: int, slo_target: float) -> float:
    """Return ``(bad / total) / (1 - slo_target)``; ``0.0`` when ``total`` is 0.

    Raises:
        ValueError: When ``slo_target`` is not in ``(0, 1)`` or the counts are
            negative or ``bad`` exceeds ``total``.
    """
    if not (isinstance(slo_target, (int, float)) and 0 < slo_target < 1):
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
    if total < 0 or bad < 0 or bad > total:
        raise ValueError(f"invalid counts bad={bad!r} total={total!r}")
    if total == 0:
        return 0.0
    return (bad / total) / (1 - slo_target)


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics of one named window ending at the snapshot time."""

    window: str
    seconds: int
    total: int
    errors: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    burn_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


class SlidingWindowTracker:
    """Track events for one service/route pair over the sliding windows.

    Args:
        slo_target: Availability objective in ``(0, 1)``, e.g. ``0.999``.
        lateness_seconds: Non-negative out-of-order tolerance.
        windows: ``(name, seconds)`` pairs; the longest one bounds retention.

    Raises:
        ValueError: On an invalid target, lateness or window definition.
    """

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_seconds: float = 60.0,
        windows: tuple[tuple[str, int], ...] = WINDOWS,
    ) -> None:
        burn_rate(0, 0, slo_target)  # validates the target
        lateness = _check_number("lateness_seconds", lateness_seconds)
        if lateness < 0:
            raise ValueError(f"lateness_seconds must be >= 0, got {lateness_seconds!r}")
        if not windows:
            raise ValueError("windows must not be empty")
        for name, seconds in windows:
            if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
                raise ValueError(f"window {name!r} must have a positive integer length")
        self.slo_target = float(slo_target)
        self.lateness_seconds = lateness
        self.windows = tuple(windows)
        self._retention = max(seconds for _, seconds in self.windows)
        self._timestamps: list[float] = []
        self._events: list[tuple[float, float, bool]] = []
        self.watermark: float | None = None
        self.late_dropped = 0

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> bool:
        """Record one event; return ``False`` when it is later than the lateness horizon."""
        ts = _check_number("timestamp", timestamp)
        latency = _check_number("latency_ms", latency_ms)
        if latency < 0:
            raise ValueError(f"latency_ms must be >= 0, got {latency_ms!r}")
        if self.watermark is not None and ts < self.watermark - self.lateness_seconds:
            self.late_dropped += 1
            return False
        index = bisect.bisect_right(self._timestamps, ts)
        self._timestamps.insert(index, ts)
        self._events.insert(index, (ts, latency, bool(is_error)))
        if self.watermark is None or ts > self.watermark:
            self.watermark = ts
        self._prune()
        return True

    def _prune(self) -> None:
        if self.watermark is None:
            return
        cutoff = self.watermark - self._retention - self.lateness_seconds
        keep = bisect.bisect_left(self._timestamps, cutoff)
        if keep:
            del self._timestamps[:keep]
            del self._events[:keep]

    def snapshot(self, now: float | None = None) -> list[WindowStats]:
        """Return one :class:`WindowStats` per window ending at ``now``.

        ``now`` defaults to the watermark; with no events it yields empty windows.
        """
        if now is None:
            now = self.watermark
        if now is None:
            return [
                WindowStats(name, seconds, 0, 0, None, None, None, 0.0)
                for name, seconds in self.windows
            ]
        end = _check_number("now", now)
        stats: list[WindowStats] = []
        for name, seconds in self.windows:
            start = end - seconds
            lo = bisect.bisect_right(self._timestamps, start)
            hi = bisect.bisect_right(self._timestamps, end)
            chunk = self._events[lo:hi]
            latencies = sorted(latency for _, latency, _ in chunk)
            errors = sum(1 for _, _, is_error in chunk if is_error)
            stats.append(
                WindowStats(
                    window=name,
                    seconds=seconds,
                    total=len(chunk),
                    errors=errors,
                    p50_ms=nearest_rank(latencies, 50),
                    p95_ms=nearest_rank(latencies, 95),
                    p99_ms=nearest_rank(latencies, 99),
                    burn_rate=burn_rate(errors, len(chunk), self.slo_target),
                )
            )
        return stats
