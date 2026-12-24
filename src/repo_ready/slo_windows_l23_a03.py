"""Sliding time-window aggregation for SLO evaluation.

Pure standard library.  :class:`SlidingWindowAggregator` accepts
``(timestamp, latency_ms, is_error)`` observations and answers, for each of
the standard windows (:data:`WINDOW_SECONDS`: 5m, 1h, 6h), the request count,
error count, exact nearest-rank p50/p95/p99 latency and the error-budget
burn rate.

Semantics:

- Timestamps are POSIX seconds (finite numbers).  A window ending at
  ``now`` covers the half-open interval ``(now - size, now]``.
- Out-of-order observations are accepted while they are no older than
  ``now - lateness_seconds``, where ``now`` is the newest timestamp seen so
  far.  Older observations are dropped and counted in ``late_dropped``.
- Observations are retained for the longest window plus the lateness
  horizon, so memory stays bounded for long streams.
- Nearest-rank percentile: for ``n`` sorted values the p-th percentile is
  the value at 1-based rank ``ceil(p / 100 * n)``.  An empty window has no
  percentiles and reports ``None``.
- Burn rate = observed error ratio / allowed error ratio ``(1 - slo_target)``.
  A window with no traffic has a burn rate of ``0.0`` (no division).
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "WINDOW_SECONDS",
    "WindowStats",
    "SlidingWindowAggregator",
    "nearest_rank",
]

#: Standard evaluation windows, name -> size in seconds.
WINDOW_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def nearest_rank(sorted_values: list[float], percentile: float) -> Optional[float]:
    """Return the nearest-rank ``percentile`` of already sorted values.

    Returns ``None`` for an empty list.

    Raises:
        ValueError: When ``percentile`` is not within ``(0, 100]``.
    """
    if not _is_number(percentile) or not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    if not sorted_values:
        return None
    # ceil(p/100 * n) computed on integers when possible avoids float drift
    # for exact boundaries such as p=50 with n=4 (rank 2, not 3).
    rank = math.ceil(percentile * len(sorted_values) / 100)
    rank = min(max(rank, 1), len(sorted_values))
    return sorted_values[rank - 1]


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics of one window ending at ``end``."""

    name: str
    end: float
    size_seconds: int
    requests: int
    errors: int
    p50_ms: Optional[float]
    p95_ms: Optional[float]
    p99_ms: Optional[float]
    error_ratio: float
    burn_rate: float

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "end": self.end,
            "size_seconds": self.size_seconds,
            "requests": self.requests,
            "errors": self.errors,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "error_ratio": self.error_ratio,
            "burn_rate": self.burn_rate,
        }


class SlidingWindowAggregator:
    """Accumulate observations and evaluate the standard sliding windows.

    Args:
        slo_target: Availability target in the open interval ``(0, 1)``,
            e.g. ``0.999``.
        lateness_seconds: Non-negative horizon for out-of-order events.
        windows: Mapping of window name to size in seconds; defaults to
            :data:`WINDOW_SECONDS`.

    Raises:
        ValueError: For an invalid target, lateness or window definition.
    """

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_seconds: float = 60.0,
        windows: Optional[dict[str, int]] = None,
    ) -> None:
        if not _is_number(slo_target) or not 0 < slo_target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
        if not _is_number(lateness_seconds) or lateness_seconds < 0:
            raise ValueError(f"lateness_seconds must be >= 0, got {lateness_seconds!r}")
        windows = dict(WINDOW_SECONDS if windows is None else windows)
        if not windows:
            raise ValueError("windows must not be empty")
        for name, size in windows.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("window names must be non-empty strings")
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                raise ValueError(f"window {name!r} size must be a positive integer")
        self.slo_target = float(slo_target)
        self.lateness_seconds = float(lateness_seconds)
        self.windows = windows
        self._retention = max(windows.values()) + self.lateness_seconds
        # Parallel sorted lists keyed by timestamp; bisect keeps insertion
        # deterministic regardless of arrival order.
        self._times: list[float] = []
        self._latencies: list[float] = []
        self._errors: list[bool] = []
        self._latest: Optional[float] = None
        self.late_dropped = 0

    @property
    def latest(self) -> Optional[float]:
        """Newest timestamp seen so far, or ``None`` when empty."""
        return self._latest

    def observe(self, timestamp: float, latency_ms: float, is_error: bool) -> bool:
        """Record one observation.

        Returns ``True`` when stored, ``False`` when dropped as too late.

        Raises:
            ValueError: When timestamp or latency is not a finite number, or
                latency is negative.
        """
        if not _is_number(timestamp):
            raise ValueError(f"timestamp must be a finite number, got {timestamp!r}")
        if not _is_number(latency_ms) or latency_ms < 0:
            raise ValueError(f"latency_ms must be a finite number >= 0, got {latency_ms!r}")
        ts = float(timestamp)
        if self._latest is not None and ts < self._latest - self.lateness_seconds:
            self.late_dropped += 1
            return False
        index = bisect.bisect_right(self._times, ts)
        self._times.insert(index, ts)
        self._latencies.insert(index, float(latency_ms))
        self._errors.insert(index, bool(is_error))
        if self._latest is None or ts > self._latest:
            self._latest = ts
            self._prune()
        return True

    def observe_many(self, observations: Iterable[tuple[float, float, bool]]) -> int:
        """Record many observations; return how many were stored."""
        return sum(1 for ts, lat, err in observations if self.observe(ts, lat, err))

    def _prune(self) -> None:
        if self._latest is None:
            return
        cutoff = self._latest - self._retention
        drop = bisect.bisect_right(self._times, cutoff)
        if drop:
            del self._times[:drop]
            del self._latencies[:drop]
            del self._errors[:drop]

    def window(self, name: str, now: Optional[float] = None) -> WindowStats:
        """Return the stats of window ``name`` ending at ``now`` (default: latest).

        Raises:
            KeyError: When ``name`` is not a configured window.
            ValueError: When ``now`` is not a finite number.
        """
        if name not in self.windows:
            raise KeyError(f"unknown window {name!r}")
        if now is None:
            end = self._latest if self._latest is not None else 0.0
        else:
            if not _is_number(now):
                raise ValueError(f"now must be a finite number, got {now!r}")
            end = float(now)
        size = self.windows[name]
        start = end - size
        lo = bisect.bisect_right(self._times, start)
        hi = bisect.bisect_right(self._times, end)
        latencies = sorted(self._latencies[lo:hi])
        requests = hi - lo
        errors = sum(1 for flag in self._errors[lo:hi] if flag)
        error_ratio = errors / requests if requests else 0.0
        allowed = 1.0 - self.slo_target
        burn_rate = error_ratio / allowed
        return WindowStats(
            name=name,
            end=end,
            size_seconds=size,
            requests=requests,
            errors=errors,
            p50_ms=nearest_rank(latencies, 50),
            p95_ms=nearest_rank(latencies, 95),
            p99_ms=nearest_rank(latencies, 99),
            error_ratio=error_ratio,
            burn_rate=burn_rate,
        )

    def windows_stats(self, now: Optional[float] = None) -> dict[str, WindowStats]:
        """Return stats for every configured window, keyed by name."""
        return {name: self.window(name, now) for name in self.windows}
