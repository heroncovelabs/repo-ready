"""Deterministic sliding time-window aggregation for SLO burn-rate evaluation.

Pure standard library.  :class:`SlidingWindowAggregator` keeps request
observations (timestamp, latency in milliseconds, success flag) and answers
for any window size:

- exact nearest-rank percentiles (p50, p95, p99) of latency;
- request, error and error-rate counts;
- error-budget burn rate: ``error_rate / (1 - slo_target)``.

Standard windows are :data:`WINDOW_SECONDS` (5m, 1h, 6h).  Timestamps are
POSIX seconds (finite numbers).  Observations arriving out of order are
accepted as long as they are no older than ``lateness_seconds`` behind the
newest timestamp seen so far; older observations are dropped and counted in
:attr:`SlidingWindowAggregator.late_dropped`.  Windows are ``(end - size, end]``:
an observation exactly ``size`` seconds old is outside, one at ``end`` is inside.

Zero traffic never divides by zero: an empty window has error rate ``0.0``,
burn rate ``0.0`` and no percentiles (``None``).
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "WINDOW_SECONDS",
    "WindowStats",
    "SlidingWindowAggregator",
    "nearest_rank",
    "burn_rate",
]

#: Standard evaluation windows in seconds: 5m, 1h, 6h.
WINDOW_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}


@dataclass(frozen=True)
class WindowStats:
    """Aggregated statistics for one window ending at ``end``."""

    window: str
    end: float
    requests: int
    errors: int
    error_rate: float
    burn_rate: float
    p50_ms: Optional[float]
    p95_ms: Optional[float]
    p99_ms: Optional[float]

    def to_dict(self) -> dict:
        return {
            "window": self.window,
            "end": self.end,
            "requests": self.requests,
            "errors": self.errors,
            "error_rate": self.error_rate,
            "burn_rate": self.burn_rate,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
        }


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def nearest_rank(sorted_values: list[float], percentile: float) -> Optional[float]:
    """Return the exact nearest-rank percentile of already sorted values.

    The rank is ``ceil(percentile / 100 * n)`` (1-based), clamped to ``[1, n]``.
    An empty list yields ``None``.

    Raises:
        ValueError: When ``percentile`` is not within ``(0, 100]``.
    """
    if not _is_number(percentile) or not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    n = len(sorted_values)
    if n == 0:
        return None
    # Integer arithmetic on the rank avoids float drift such as 0.95 * 100 != 95.
    rank = math.ceil(percentile * n / 100 - 1e-12)
    rank = min(max(rank, 1), n)
    return sorted_values[rank - 1]


def burn_rate(error_rate: float, slo_target: float) -> float:
    """Return ``error_rate / (1 - slo_target)``.

    A burn rate of 1.0 consumes the error budget exactly over the SLO period.

    Raises:
        ValueError: When ``slo_target`` is not within ``(0, 1)`` or
            ``error_rate`` is not within ``[0, 1]``.
    """
    if not _is_number(slo_target) or not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
    if not _is_number(error_rate) or not 0 <= error_rate <= 1:
        raise ValueError(f"error_rate must be in [0, 1], got {error_rate!r}")
    return error_rate / (1 - slo_target)


class SlidingWindowAggregator:
    """Keep observations and answer windowed statistics deterministically.

    Args:
        slo_target: Availability objective in ``(0, 1)``, e.g. ``0.999``.
        lateness_seconds: How far behind the newest timestamp an
            out-of-order observation may arrive and still be kept (``>= 0``).
    """

    def __init__(self, slo_target: float = 0.999, lateness_seconds: float = 60.0) -> None:
        # Validate eagerly so a bad SLO fails at construction, not at report time.
        burn_rate(0.0, slo_target)
        if not _is_number(lateness_seconds) or lateness_seconds < 0:
            raise ValueError(f"lateness_seconds must be a finite number >= 0, got {lateness_seconds!r}")
        self.slo_target = slo_target
        self.lateness_seconds = float(lateness_seconds)
        self.late_dropped = 0
        self._times: list[float] = []
        self._latencies: list[float] = []
        self._errors: list[bool] = []
        self._newest: Optional[float] = None

    @property
    def newest(self) -> Optional[float]:
        """Newest accepted timestamp, or ``None`` before any observation."""
        return self._newest

    def __len__(self) -> int:
        return len(self._times)

    def add(self, timestamp: float, latency_ms: float, success: bool) -> bool:
        """Record one observation; return ``False`` when it was too late to keep.

        Raises:
            ValueError: When ``timestamp`` or ``latency_ms`` is not a finite
                number, or ``latency_ms`` is negative.
        """
        if not _is_number(timestamp):
            raise ValueError(f"timestamp must be a finite number, got {timestamp!r}")
        if not _is_number(latency_ms) or latency_ms < 0:
            raise ValueError(f"latency_ms must be a finite number >= 0, got {latency_ms!r}")
        if not isinstance(success, bool):
            raise ValueError(f"success must be a bool, got {success!r}")
        if self._newest is not None and timestamp < self._newest - self.lateness_seconds:
            self.late_dropped += 1
            return False
        # Keep the list sorted by timestamp so window queries are binary searches.
        index = bisect.bisect_right(self._times, timestamp)
        self._times.insert(index, float(timestamp))
        self._latencies.insert(index, float(latency_ms))
        self._errors.insert(index, not success)
        if self._newest is None or timestamp > self._newest:
            self._newest = float(timestamp)
        self._evict()
        return True

    def _evict(self) -> None:
        # Drop observations that can never fall inside any standard window again.
        if self._newest is None:
            return
        horizon = self._newest - max(WINDOW_SECONDS.values()) - self.lateness_seconds
        cut = bisect.bisect_left(self._times, horizon)
        if cut > 0:
            del self._times[:cut]
            del self._latencies[:cut]
            del self._errors[:cut]

    def window(self, name: str, end: Optional[float] = None) -> WindowStats:
        """Return statistics for the named standard window ending at ``end``.

        ``end`` defaults to the newest accepted timestamp (``0.0`` when empty).

        Raises:
            ValueError: When ``name`` is not a standard window or ``end`` is
                not a finite number.
        """
        if name not in WINDOW_SECONDS:
            raise ValueError(f"unknown window {name!r}; expected one of {', '.join(WINDOW_SECONDS)}")
        if end is None:
            end = self._newest if self._newest is not None else 0.0
        if not _is_number(end):
            raise ValueError(f"end must be a finite number, got {end!r}")
        start = end - WINDOW_SECONDS[name]
        # Exclude an event exactly `size` seconds old: the lower bound is open.
        lo = bisect.bisect_right(self._times, start)
        # Windows are (end - size, end]: the newest event (at end) is included.
        hi = bisect.bisect_right(self._times, end)
        latencies = sorted(self._latencies[lo:hi])
        requests = hi - lo
        errors = sum(1 for flag in self._errors[lo:hi] if flag)
        # Empty windows have no traffic: report zero rates rather than dividing by zero.
        error_rate = errors / requests if requests else 0.0
        return WindowStats(
            window=name,
            end=float(end),
            requests=requests,
            errors=errors,
            error_rate=error_rate,
            burn_rate=burn_rate(error_rate, self.slo_target),
            p50_ms=nearest_rank(latencies, 50),
            p95_ms=nearest_rank(latencies, 95),
            p99_ms=nearest_rank(latencies, 99),
        )

    def windows(self, end: Optional[float] = None) -> dict[str, WindowStats]:
        """Return statistics for every standard window, shortest first."""
        return {name: self.window(name, end) for name in WINDOW_SECONDS}
