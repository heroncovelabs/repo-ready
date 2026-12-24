"""Sliding time-window latency and error-budget aggregation for SLO tracking.

Pure standard library.  :class:`SlidingWindowAggregator` collects
``(timestamp, latency_ms, error)`` events and answers, for the fixed windows
``5m``, ``1h`` and ``6h``, with a request count, error count, error rate,
exact nearest-rank p50/p95/p99 latency and an error-budget burn rate.

Semantics:

- A window ending at ``now`` contains events with ``now - duration < ts <= now``.
  ``now`` defaults to the aggregator's watermark (the newest timestamp seen).
- Events may arrive out of order.  An event older than
  ``watermark - max_lateness_seconds`` is refused and counted as late; events
  inside the lateness horizon are accepted and placed in timestamp order.
- The burn rate is ``error_rate / (1 - slo_target)``.  A window with no traffic
  has a burn rate of ``0.0`` and no percentiles (``None``) instead of raising.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Any, Iterable

__all__ = [
    "WINDOW_SECONDS",
    "WindowStats",
    "SlidingWindowAggregator",
    "burn_rate",
    "nearest_rank_percentile",
    "validate_lateness",
    "validate_slo_target",
]

#: Sliding windows, name -> duration in seconds.
WINDOW_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

_MAX_WINDOW = max(WINDOW_SECONDS.values())


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_slo_target(slo_target: Any) -> float:
    """Return ``slo_target`` as a float, requiring ``0 < target < 1``."""
    if not _is_real(slo_target) or not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be a finite number in (0, 1), got {slo_target!r}")
    return float(slo_target)


def validate_lateness(max_lateness_seconds: Any) -> float:
    """Return the lateness horizon as a float, requiring a finite value >= 0."""
    if not _is_real(max_lateness_seconds) or max_lateness_seconds < 0:
        raise ValueError(
            f"max_lateness_seconds must be a finite number >= 0, got {max_lateness_seconds!r}"
        )
    return float(max_lateness_seconds)


def nearest_rank_percentile(values: Iterable[float], pct: float) -> float:
    """Return the exact nearest-rank percentile ``pct`` (0 < pct <= 100) of ``values``.

    The rank is ``ceil(pct * n / 100)`` (1-based) over the sorted values.
    Raises :class:`ValueError` for an empty input or an out-of-range ``pct``.
    """
    if not _is_real(pct) or not 0 < pct <= 100:
        raise ValueError(f"pct must be a finite number in (0, 100], got {pct!r}")
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot compute a percentile of no values")
    n = len(ordered)
    rank = math.ceil(pct * n / 100)
    rank = min(max(rank, 1), n)
    return float(ordered[rank - 1])


def burn_rate(error_rate: float, slo_target: float) -> float:
    """Return ``error_rate / (1 - slo_target)``, rounded to 9 decimals.

    ``error_rate`` must lie in ``[0, 1]``.  Rounding removes float noise so that
    a burn rate that is mathematically exactly a threshold compares as equal.
    """
    target = validate_slo_target(slo_target)
    if not _is_real(error_rate) or not 0 <= error_rate <= 1:
        raise ValueError(f"error_rate must be a finite number in [0, 1], got {error_rate!r}")
    return round(float(error_rate) / (1.0 - target), 9)


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics for one window.  Percentiles are ``None`` without traffic."""

    window: str
    count: int
    errors: int
    error_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    burn_rate: float


class SlidingWindowAggregator:
    """Accumulate events and report stats for the 5m, 1h and 6h windows."""

    def __init__(self, slo_target: float = 0.999, max_lateness_seconds: float = 0.0) -> None:
        self.slo_target = validate_slo_target(slo_target)
        self.max_lateness_seconds = validate_lateness(max_lateness_seconds)
        # Sorted list of (timestamp, latency_ms, error) tuples.
        self._events: list[tuple[float, float, bool]] = []
        self._watermark: float | None = None
        self.accepted = 0
        self.late_dropped = 0

    @property
    def watermark(self) -> float | None:
        """Newest accepted timestamp, or ``None`` before any event."""
        return self._watermark

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency_ms: float, error: bool) -> bool:
        """Add one event.  Returns ``False`` (and counts it) when it is too late."""
        if not _is_real(timestamp):
            raise ValueError(f"timestamp must be a finite number, got {timestamp!r}")
        if not _is_real(latency_ms) or latency_ms < 0:
            raise ValueError(f"latency_ms must be a finite number >= 0, got {latency_ms!r}")
        if not isinstance(error, bool):
            raise ValueError(f"error must be a bool, got {error!r}")
        ts = float(timestamp)
        if self._watermark is not None and ts < self._watermark - self.max_lateness_seconds:
            self.late_dropped += 1
            return False
        bisect.insort(self._events, (ts, float(latency_ms), error))
        self.accepted += 1
        if self._watermark is None or ts > self._watermark:
            self._watermark = ts
            cutoff = self._watermark - _MAX_WINDOW
            # Drop everything at or before the cutoff; no window can reach it.
            idx = bisect.bisect_right(self._events, (cutoff, math.inf))
            del self._events[:idx]
        return True

    def stats(self, window: str, now: float | None = None) -> WindowStats:
        """Return the stats of ``window`` ending at ``now`` (default: watermark)."""
        if window not in WINDOW_SECONDS:
            raise ValueError(f"unknown window {window!r}; expected one of {sorted(WINDOW_SECONDS)}")
        end = self._watermark if now is None else now
        if end is None:
            return WindowStats(window, 0, 0, 0.0, None, None, None, 0.0)
        if not _is_real(end):
            raise ValueError(f"now must be a finite number, got {end!r}")
        start = float(end) - WINDOW_SECONDS[window]
        lo = bisect.bisect_right(self._events, (start, math.inf))
        hi = bisect.bisect_right(self._events, (float(end), math.inf))
        selected = self._events[lo:hi]
        count = len(selected)
        if count == 0:
            return WindowStats(window, 0, 0, 0.0, None, None, None, 0.0)
        errors = sum(1 for _, _, err in selected if err)
        error_rate = errors / count
        latencies = [lat for _, lat, _ in selected]
        return WindowStats(
            window=window,
            count=count,
            errors=errors,
            error_rate=error_rate,
            p50_ms=nearest_rank_percentile(latencies, 50),
            p95_ms=nearest_rank_percentile(latencies, 95),
            p99_ms=nearest_rank_percentile(latencies, 99),
            burn_rate=burn_rate(error_rate, self.slo_target),
        )

    def all_stats(self, now: float | None = None) -> dict[str, WindowStats]:
        """Return stats for every window, keyed by window name in definition order."""
        return {name: self.stats(name, now) for name in WINDOW_SECONDS}
