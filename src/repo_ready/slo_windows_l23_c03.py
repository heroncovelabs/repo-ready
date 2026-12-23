"""Sliding time-window aggregation for service latency and error budgets.

Pure standard library.  A :class:`SlidingWindowAggregator` keeps request events
(timestamp, latency, error flag) and answers, for each window in
:data:`WINDOW_SECONDS` (``5m``, ``1h``, ``6h``) ending at a caller-supplied
``now``, the request count, error count, error rate, burn rate and exact
nearest-rank p50/p95/p99 latency.

Window semantics: a window ending at ``now`` covers the half-open interval
``(now - length, now]``.  An event exactly ``length`` seconds old is outside.

Burn rate is ``error_rate / (1 - slo_target)``: a burn rate of 1.0 consumes the
error budget exactly at the rate the SLO allows.  A window without traffic has
error rate and burn rate ``0.0`` and percentiles ``None``; no division by zero
is ever performed.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Optional, Sequence

__all__ = [
    "WINDOW_ORDER",
    "WINDOW_SECONDS",
    "Event",
    "SlidingWindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank",
    "percentiles",
    "validate_slo_target",
]

#: Window name -> length in seconds.
WINDOW_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
#: Window names from shortest to longest.
WINDOW_ORDER: tuple[str, ...] = ("5m", "1h", "6h")


def validate_slo_target(slo_target: float) -> float:
    """Return ``slo_target`` if it is a finite number in ``(0, 1)``.

    Raises :class:`ValueError` otherwise (including for booleans and
    non-numeric values, which raise :class:`TypeError`).
    """
    if isinstance(slo_target, bool) or not isinstance(slo_target, (int, float)):
        raise TypeError("slo_target must be a number")
    if not math.isfinite(slo_target) or not 0 < slo_target < 1:
        raise ValueError("slo_target must be a finite number strictly between 0 and 1")
    return float(slo_target)


def nearest_rank(sorted_values: Sequence[float], percent: float) -> Optional[float]:
    """Return the nearest-rank percentile of already sorted values.

    The rank is ``ceil(percent / 100 * n)`` (1-based), clamped to ``[1, n]``.
    Returns ``None`` for an empty sequence.  ``percent`` must be in ``(0, 100]``.
    """
    if isinstance(percent, bool) or not isinstance(percent, (int, float)):
        raise TypeError("percent must be a number")
    if not math.isfinite(percent) or not 0 < percent <= 100:
        raise ValueError("percent must be in the interval (0, 100]")
    n = len(sorted_values)
    if n == 0:
        return None
    rank = math.ceil(Fraction(percent) * n / 100)
    rank = min(max(rank, 1), n)
    return sorted_values[rank - 1]


def percentiles(values: Iterable[float]) -> dict[str, Optional[float]]:
    """Return exact nearest-rank ``p50``, ``p95`` and ``p99`` of ``values``."""
    ordered = sorted(values)
    return {
        "p50": nearest_rank(ordered, 50),
        "p95": nearest_rank(ordered, 95),
        "p99": nearest_rank(ordered, 99),
    }


def burn_rate(error_rate: float, slo_target: float) -> float:
    """Return ``error_rate / (1 - slo_target)``; ``0.0`` when there is no error."""
    target = validate_slo_target(slo_target)
    if error_rate < 0:
        raise ValueError("error_rate must not be negative")
    return float(error_rate) / (1.0 - target)


@dataclass(frozen=True)
class Event:
    """One request observation."""

    timestamp: float
    latency_ms: float
    error: bool


@dataclass(frozen=True)
class WindowStats:
    """Aggregated statistics of one window ending at ``now``."""

    window: str
    now: float
    requests: int
    errors: int
    error_rate: float
    burn_rate: float
    p50_ms: Optional[float]
    p95_ms: Optional[float]
    p99_ms: Optional[float]


class SlidingWindowAggregator:
    """Store events and compute windowed statistics deterministically.

    Events are kept sorted by ``(timestamp, latency_ms, error)`` so results do
    not depend on insertion order.
    """

    def __init__(self, slo_target: float = 0.999) -> None:
        self.slo_target = validate_slo_target(slo_target)
        self._events: list[tuple[float, float, bool]] = []

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency_ms: float, error: bool) -> None:
        """Record one event; timestamps and latencies must be finite numbers."""
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
            raise TypeError("timestamp must be a number")
        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float)):
            raise TypeError("latency_ms must be a number")
        if not math.isfinite(latency_ms) or latency_ms < 0:
            raise ValueError("latency_ms must be a finite non-negative number")
        bisect.insort(self._events, (float(timestamp), float(latency_ms), bool(error)))

    def prune(self, before: float) -> int:
        """Drop events with ``timestamp <= before``; return how many were dropped."""
        cut = bisect.bisect_right(self._events, (float(before), math.inf, True))
        del self._events[:cut]
        return cut

    def stats(self, window: str, now: float) -> WindowStats:
        """Return the statistics of ``window`` ending at ``now``."""
        if window not in WINDOW_SECONDS:
            raise ValueError(f"unknown window {window!r}; expected one of {WINDOW_ORDER}")
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError("now must be a finite number")
        start = now - WINDOW_SECONDS[window]
        selected = [
            (latency, error)
            for ts, latency, error in self._events
            if start < ts <= now
        ]
        requests = len(selected)
        errors = sum(1 for _, error in selected if error)
        error_rate = errors / requests if requests else 0.0
        pcts = percentiles(latency for latency, _ in selected)
        return WindowStats(
            window=window,
            now=float(now),
            requests=requests,
            errors=errors,
            error_rate=error_rate,
            burn_rate=burn_rate(error_rate, self.slo_target),
            p50_ms=pcts["p50"],
            p95_ms=pcts["p95"],
            p99_ms=pcts["p99"],
        )

    def all_stats(self, now: float) -> dict[str, WindowStats]:
        """Return statistics for every window in :data:`WINDOW_ORDER`."""
        return {window: self.stats(window, now) for window in WINDOW_ORDER}
