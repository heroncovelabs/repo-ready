"""Sliding time-window aggregation for SLO latency and error-budget burn rate.

Pure standard library.  :class:`SlidingWindowAggregator` keeps timestamped
request observations (latency in milliseconds plus an ``is_error`` flag) and
answers, for each standard window (:data:`WINDOWS`: ``5m``, ``1h``, ``6h``)
ending at a reference time:

- the request count and error count;
- exact nearest-rank p50 / p95 / p99 latency (``None`` when there is no
  traffic, never a division error);
- the error-budget burn rate: ``error_ratio / (1 - slo_target)``.

Out-of-order observations are accepted as long as they are no older than
``lateness_seconds`` behind the newest timestamp seen so far; older ones are
dropped and counted in :attr:`SlidingWindowAggregator.late_dropped`.  Window
evaluation is deterministic: the window is the half-open interval
``(end - seconds, end]``.
"""

from __future__ import annotations

import math
from bisect import bisect_right, insort
from dataclasses import dataclass
from typing import Any

__all__ = [
    "WINDOWS",
    "SlidingWindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank",
]

#: Standard evaluation windows, name -> length in seconds.
WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}


def nearest_rank(sorted_values: list[float], percentile: float) -> float | None:
    """Return the exact nearest-rank percentile of an already sorted list.

    The rank is ``ceil(percentile / 100 * n)`` (1-based), clamped to ``[1, n]``.
    Returns ``None`` for an empty list.

    Raises:
        ValueError: When ``percentile`` is not in ``(0, 100]``.
    """
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise ValueError("percentile must be a number")
    if not math.isfinite(percentile) or not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    n = len(sorted_values)
    if n == 0:
        return None
    rank = math.ceil(percentile / 100.0 * n)
    # Float error can push ceil() one too high (e.g. 0.07 * 100 -> 7.000001);
    # the rank is an integer by definition, so clamp rather than trust floats.
    rank = min(max(rank, 1), n)
    return sorted_values[rank - 1]


def burn_rate(error_count: int, total_count: int, slo_target: float) -> float:
    """Return ``error_ratio / error_budget`` for one window.

    A window with no traffic burns nothing and returns ``0.0``.

    Raises:
        ValueError: When the counts are negative, errors exceed the total, or
            ``slo_target`` is not in ``(0, 1)``.
    """
    if error_count < 0 or total_count < 0:
        raise ValueError("counts must be non-negative")
    if error_count > total_count:
        raise ValueError("error_count cannot exceed total_count")
    if isinstance(slo_target, bool) or not isinstance(slo_target, (int, float)):
        raise ValueError("slo_target must be a number")
    if not math.isfinite(slo_target) or not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
    if total_count == 0:
        return 0.0
    budget = 1.0 - slo_target
    return (error_count / total_count) / budget


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics for one named window ending at ``end``."""

    name: str
    seconds: int
    end: float
    requests: int
    errors: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    burn_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seconds": self.seconds,
            "end": self.end,
            "requests": self.requests,
            "errors": self.errors,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "burn_rate": self.burn_rate,
        }


def _is_finite_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class SlidingWindowAggregator:
    """Keep observations and evaluate the standard windows deterministically.

    Args:
        slo_target: Availability objective in ``(0, 1)``, e.g. ``0.999``.
        lateness_seconds: How far behind the newest timestamp an observation
            may arrive and still be kept.  ``0`` keeps only events at or after
            the newest timestamp (equal timestamps are kept).
        retention_seconds: Observations older than ``newest - retention`` are
            pruned.  Defaults to the largest window plus the lateness horizon.
    """

    def __init__(
        self,
        slo_target: float,
        lateness_seconds: float = 0.0,
        retention_seconds: float | None = None,
    ) -> None:
        if isinstance(slo_target, bool) or not _is_finite_real(slo_target) or not 0 < slo_target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
        if not _is_finite_real(lateness_seconds) or lateness_seconds < 0:
            raise ValueError(f"lateness_seconds must be a finite number >= 0, got {lateness_seconds!r}")
        if retention_seconds is None:
            retention_seconds = max(WINDOWS.values()) + lateness_seconds
        if not _is_finite_real(retention_seconds) or retention_seconds < max(WINDOWS.values()):
            raise ValueError(
                f"retention_seconds must be >= {max(WINDOWS.values())} (largest window), "
                f"got {retention_seconds!r}"
            )
        self.slo_target = float(slo_target)
        self.lateness_seconds = float(lateness_seconds)
        self.retention_seconds = float(retention_seconds)
        self.late_dropped = 0
        self._newest: float | None = None
        # Kept sorted by timestamp; each entry is (timestamp, latency_ms, is_error).
        self._events: list[tuple[float, float, bool]] = []

    @property
    def newest(self) -> float | None:
        """Newest observation timestamp accepted so far, or ``None``."""
        return self._newest

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> bool:
        """Record one observation.  Returns ``False`` if it was too late and dropped.

        Raises:
            ValueError: When ``timestamp`` or ``latency_ms`` is not a finite
                number, ``latency_ms`` is negative, or ``is_error`` is not a bool.
        """
        if not _is_finite_real(timestamp):
            raise ValueError(f"timestamp must be a finite number, got {timestamp!r}")
        if not _is_finite_real(latency_ms) or latency_ms < 0:
            raise ValueError(f"latency_ms must be a finite number >= 0, got {latency_ms!r}")
        if not isinstance(is_error, bool):
            raise ValueError(f"is_error must be a bool, got {is_error!r}")
        timestamp = float(timestamp)
        if self._newest is not None and timestamp < self._newest - self.lateness_seconds:
            self.late_dropped += 1
            return False
        insort(self._events, (timestamp, float(latency_ms), is_error))
        if self._newest is None or timestamp > self._newest:
            self._newest = timestamp
            self._prune()
        return True

    def _prune(self) -> None:
        if self._newest is None:
            return
        cutoff = self._newest - self.retention_seconds
        # Events at or before the cutoff can never be inside a window again.
        index = bisect_right(self._events, (cutoff, math.inf, True))
        if index:
            del self._events[:index]

    def window(self, name: str, end: float | None = None) -> WindowStats:
        """Return the stats of window ``name`` ending at ``end`` (default: newest).

        Raises:
            ValueError: When ``name`` is not a standard window, ``end`` is not
                finite, or no reference time is available (no observations and
                no ``end``).
        """
        if name not in WINDOWS:
            raise ValueError(f"unknown window {name!r}; expected one of {', '.join(WINDOWS)}")
        if end is None:
            if self._newest is None:
                raise ValueError("no observations yet; pass an explicit end time")
            end = self._newest
        elif not _is_finite_real(end):
            raise ValueError(f"end must be a finite number, got {end!r}")
        end = float(end)
        seconds = WINDOWS[name]
        start = end - seconds
        lo = bisect_right(self._events, (start, math.inf, True))
        hi = bisect_right(self._events, (end, math.inf, True))
        selected = self._events[lo:hi]
        latencies = sorted(latency for _, latency, _ in selected)
        errors = sum(1 for _, _, is_error in selected if is_error)
        total = len(selected)
        return WindowStats(
            name=name,
            seconds=seconds,
            end=end,
            requests=total,
            errors=errors,
            p50_ms=nearest_rank(latencies, 50),
            p95_ms=nearest_rank(latencies, 95),
            p99_ms=nearest_rank(latencies, 99),
            burn_rate=burn_rate(errors, total, self.slo_target),
        )

    def windows(self, end: float | None = None) -> dict[str, WindowStats]:
        """Return the stats of every standard window, keyed by name."""
        return {name: self.window(name, end) for name in WINDOWS}
