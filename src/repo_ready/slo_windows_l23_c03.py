"""Deterministic sliding time-window aggregation for SLO tracking.

An :class:`SlidingWindowAggregator` keeps request events ordered by timestamp
and reports, for each configured window (5m, 1h and 6h by default), the
request and error counts, exact nearest-rank p50/p95/p99 latencies and the
error-budget burn rate.

Windows are anchored at the newest timestamp seen so far and cover the
half-open interval ``(now - size, now]``.  Events may arrive out of order: an
event is accepted while its timestamp is no older than ``newest - lateness_s``
and is otherwise rejected as too late.  Windows without traffic report zero
counts, ``None`` percentiles and a burn rate of ``0.0``.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_WINDOWS: tuple[tuple[str, int], ...] = (
    ("5m", 5 * 60),
    ("1h", 60 * 60),
    ("6h", 6 * 60 * 60),
)
PERCENTILES: tuple[int, ...] = (50, 95, 99)


@dataclass(frozen=True)
class Event:
    """A single request observation."""

    timestamp: float
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics for one time window."""

    window: str
    requests: int
    errors: int
    error_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    burn_rate: float


def nearest_rank_percentile(sorted_values: Sequence[float], pct: float) -> float | None:
    """Return the exact nearest-rank percentile of already sorted values.

    The rank is ``ceil(pct / 100 * n)`` (at least 1); ``None`` is returned for
    an empty sequence.
    """
    if not 0 < pct <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {pct}")
    if not sorted_values:
        return None
    rank = max(1, math.ceil(pct / 100 * len(sorted_values)))
    return sorted_values[rank - 1]


def burn_rate(errors: int, requests: int, slo_target: float) -> float:
    """Return how fast the error budget is consumed (1.0 = exactly on budget).

    A window without requests burns no budget and yields ``0.0``.
    """
    if not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")
    if requests == 0:
        return 0.0
    return (errors / requests) / (1 - slo_target)


class SlidingWindowAggregator:
    """Timestamp-ordered event store with per-window SLO statistics."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_s: float = 60.0,
        windows: Sequence[tuple[str, int]] = DEFAULT_WINDOWS,
    ) -> None:
        if not 0 < slo_target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be >= 0, got {lateness_s}")
        if not windows:
            raise ValueError("at least one window is required")
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.windows = tuple(windows)
        self._horizon = max(size for _, size in self.windows)
        # Kept sorted by (timestamp, arrival sequence) for stable ordering.
        self._keys: list[tuple[float, int]] = []
        self._events: list[Event] = []
        self._seq = 0
        self._newest: float | None = None
        self.late_dropped = 0

    @property
    def newest(self) -> float | None:
        """The newest accepted timestamp, or ``None`` before any event."""
        return self._newest

    def add(self, event: Event) -> bool:
        """Insert an event; return ``False`` if it is beyond the lateness horizon."""
        if self._newest is not None and event.timestamp < self._newest - self.lateness_s:
            self.late_dropped += 1
            return False
        key = (event.timestamp, self._seq)
        self._seq += 1
        index = bisect.bisect_right(self._keys, key)
        self._keys.insert(index, key)
        self._events.insert(index, event)
        if self._newest is None or event.timestamp > self._newest:
            self._newest = event.timestamp
            self._evict()
        return True

    def _evict(self) -> None:
        assert self._newest is not None
        cutoff = bisect.bisect_right(self._keys, (self._newest - self._horizon, math.inf))
        del self._keys[:cutoff]
        del self._events[:cutoff]

    def stats(self) -> list[WindowStats]:
        """Return statistics for every window, in configured order."""
        return [self._window_stats(name, size) for name, size in self.windows]

    def _window_stats(self, name: str, size: int) -> WindowStats:
        if self._newest is None:
            selected: list[Event] = []
        else:
            start = bisect.bisect_right(self._keys, (self._newest - size, math.inf))
            selected = self._events[start:]
        requests = len(selected)
        errors = sum(1 for event in selected if event.is_error)
        latencies = sorted(event.latency_ms for event in selected)
        p50, p95, p99 = (nearest_rank_percentile(latencies, pct) for pct in PERCENTILES)
        return WindowStats(
            window=name,
            requests=requests,
            errors=errors,
            error_rate=errors / requests if requests else 0.0,
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
            burn_rate=burn_rate(errors, requests, self.slo_target),
        )
