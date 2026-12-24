"""Sliding time-window aggregation for service latency and error budgets.

Pure standard library.  :class:`SlidingWindowStore` keeps :class:`Sample`
observations per ``(service, route)`` pair and answers, for any evaluation
time ``now``, the :class:`WindowStats` of each window in :data:`WINDOWS`
(5 minutes, 1 hour and 6 hours).  A window covers the half-open interval
``(now - seconds, now]``.

- Percentiles use the exact nearest-rank method (:func:`nearest_rank`).
- ``error_rate`` is ``errors / total`` and ``burn_rate`` is
  ``error_rate / (1 - slo_target)``.  A window without traffic reports zero
  for both rates and ``None`` for every percentile, never a division error.
- Samples may arrive out of order.  A sample is accepted while its timestamp
  is no older than ``lateness_seconds`` before the newest timestamp seen so
  far; older samples are rejected and counted in ``late_count``.

Invalid constructor or query arguments raise :class:`ValueError` or
:class:`TypeError`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "DEFAULT_SLO_TARGET",
    "WINDOWS",
    "Sample",
    "SlidingWindowStore",
    "WindowStats",
    "compute_window_stats",
    "nearest_rank",
]

#: Window name and length in seconds, shortest first.
WINDOWS: tuple[tuple[str, float], ...] = (("5m", 300.0), ("1h", 3600.0), ("6h", 21600.0))
DEFAULT_SLO_TARGET = 0.999
_LONGEST_WINDOW = max(seconds for _, seconds in WINDOWS)
_PRUNE_EVERY = 1000


@dataclass(frozen=True)
class Sample:
    """One request observation.  ``is_error`` marks a failed request."""

    timestamp: float
    service: str
    route: str
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class WindowStats:
    """Aggregates of one window.  Percentiles are ``None`` without traffic."""

    window: str
    total: int
    errors: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    error_rate: float
    burn_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def nearest_rank(sorted_values: Sequence[float], percentile: float) -> float | None:
    """Return the nearest-rank ``percentile`` of already sorted values.

    The rank is ``ceil(percentile * n / 100)`` clamped to ``1..n``.  Returns
    ``None`` when there are no values.

    Raises:
        TypeError: When ``percentile`` is not a number.
        ValueError: When ``percentile`` is outside ``(0, 100]``.
    """
    pct = _check_number(percentile, "percentile")
    if not 0 < pct <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    n = len(sorted_values)
    if n == 0:
        return None
    rank = min(max(math.ceil(pct * n / 100), 1), n)
    return sorted_values[rank - 1]


def _validate_target(slo_target: object) -> float:
    target = _check_number(slo_target, "slo_target")
    if not 0 < target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
    return target


def compute_window_stats(
    samples: Sequence[Sample],
    now: float,
    window: str,
    window_seconds: float,
    slo_target: float = DEFAULT_SLO_TARGET,
) -> WindowStats:
    """Aggregate the samples inside ``(now - window_seconds, now]``."""
    target = _validate_target(slo_target)
    start = now - window_seconds
    selected = [sample for sample in samples if start < sample.timestamp <= now]
    total = len(selected)
    errors = sum(1 for sample in selected if sample.is_error)
    latencies = sorted(sample.latency_ms for sample in selected)
    error_rate = errors / total if total else 0.0
    burn_rate = error_rate / (1 - target)
    return WindowStats(
        window=window,
        total=total,
        errors=errors,
        p50_ms=nearest_rank(latencies, 50),
        p95_ms=nearest_rank(latencies, 95),
        p99_ms=nearest_rank(latencies, 99),
        error_rate=error_rate,
        burn_rate=burn_rate,
    )


class SlidingWindowStore:
    """Keep samples per ``(service, route)`` and evaluate the sliding windows.

    Args:
        slo_target: Availability objective in ``(0, 1)``, e.g. ``0.999``.
        lateness_seconds: How far behind the newest timestamp a sample may
            arrive and still be accepted.  Must be finite and ``>= 0``.
    """

    def __init__(
        self, slo_target: float = DEFAULT_SLO_TARGET, lateness_seconds: float = 0.0
    ) -> None:
        self.slo_target = _validate_target(slo_target)
        lateness = _check_number(lateness_seconds, "lateness_seconds")
        if lateness < 0:
            raise ValueError(f"lateness_seconds must be >= 0, got {lateness_seconds!r}")
        self.lateness_seconds = lateness
        self._samples: dict[tuple[str, str], list[Sample]] = {}
        self._max_timestamp: float | None = None
        self._since_prune = 0
        self.accepted_count = 0
        self.late_count = 0

    @property
    def max_timestamp(self) -> float | None:
        """Newest timestamp accepted so far, or ``None`` when empty."""
        return self._max_timestamp

    def add(self, sample: Sample) -> bool:
        """Store ``sample`` unless it is later than the lateness horizon allows.

        Returns ``True`` when accepted and ``False`` when it was too late.
        """
        if not isinstance(sample, Sample):
            raise TypeError(f"sample must be a Sample, got {type(sample).__name__}")
        timestamp = _check_number(sample.timestamp, "timestamp")
        service = _check_text(sample.service, "service")
        route = _check_text(sample.route, "route")
        if self._max_timestamp is not None and timestamp < self._max_timestamp - self.lateness_seconds:
            self.late_count += 1
            return False
        self._samples.setdefault((service, route), []).append(sample)
        self.accepted_count += 1
        if self._max_timestamp is None or timestamp > self._max_timestamp:
            self._max_timestamp = timestamp
        self._since_prune += 1
        if self._since_prune >= _PRUNE_EVERY:
            self._prune()
        return True

    def _prune(self) -> None:
        """Drop samples that no window can reach any more."""
        self._since_prune = 0
        if self._max_timestamp is None:
            return
        cutoff = self._max_timestamp - _LONGEST_WINDOW
        for key in list(self._samples):
            kept = [sample for sample in self._samples[key] if sample.timestamp > cutoff]
            if kept:
                self._samples[key] = kept
            else:
                del self._samples[key]

    def keys(self) -> list[tuple[str, str]]:
        """Sorted ``(service, route)`` pairs that have stored samples."""
        return sorted(self._samples)

    def window_stats(
        self, service: str, route: str, now: float | None = None
    ) -> dict[str, WindowStats]:
        """Return the stats of every window in :data:`WINDOWS` at ``now``.

        ``now`` defaults to the newest accepted timestamp.  With no traffic at
        all, every window reports zero totals.
        """
        _check_text(service, "service")
        _check_text(route, "route")
        if now is None:
            now = self._max_timestamp
        if now is None:
            now = 0.0
        else:
            now = _check_number(now, "now")
        samples = self._samples.get((service, route), [])
        return {
            name: compute_window_stats(samples, now, name, seconds, self.slo_target)
            for name, seconds in WINDOWS
        }
