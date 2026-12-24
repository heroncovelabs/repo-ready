"""Sliding time-window latency aggregation with exact percentiles and burn rates.

Pure standard library.  :class:`LatencyWindowTracker` keeps timestamped request
samples (``timestamp`` in epoch seconds, ``latency_ms``, ``is_error``) sorted by
time.  Samples arriving out of order are accepted while they are no older than
``lateness_seconds`` behind the newest timestamp seen (the watermark); older
samples are counted in ``late_dropped`` and ignored.

:meth:`LatencyWindowTracker.summarize` evaluates one of the windows in
:data:`WINDOW_SECONDS` (``5m``, ``1h``, ``6h``) ending at ``now`` (defaulting to
the watermark).  A window covers the half-open interval ``(now - size, now]``.
Percentiles use the exact nearest-rank method: for percentile ``q`` over ``n``
sorted values the result is the value at 1-based rank ``ceil(q * n / 100)``.

Burn rate is ``(errors / total) / (1 - slo_target)``.  A window without traffic
has no errors and a burn rate of ``0.0``; its percentiles are ``None``.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "MAX_WINDOW_SECONDS",
    "WINDOW_NAMES",
    "WINDOW_SECONDS",
    "LatencyWindowTracker",
    "WindowSummary",
    "burn_rate",
    "nearest_rank",
]

#: Window name to length in seconds, in evaluation order.
WINDOW_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
WINDOW_NAMES: tuple[str, ...] = tuple(WINDOW_SECONDS)
MAX_WINDOW_SECONDS: int = max(WINDOW_SECONDS.values())


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _non_negative(value: object, name: str) -> float:
    number = _finite_number(value, name)
    if number < 0:
        raise ValueError(f"{name} must be >= 0")
    return number


def _validate_target(slo_target: object) -> float:
    target = _finite_number(slo_target, "slo_target")
    if not 0 < target < 1:
        raise ValueError("slo_target must be strictly between 0 and 1")
    return target


def nearest_rank(values: Iterable[float], percentile: float) -> float:
    """Return the exact nearest-rank ``percentile`` of ``values``.

    ``percentile`` must be in ``(0, 100]``; ``values`` must be non-empty.
    """
    q = _finite_number(percentile, "percentile")
    if not 0 < q <= 100:
        raise ValueError("percentile must be in (0, 100]")
    ordered = sorted(_finite_number(v, "value") for v in values)
    if not ordered:
        raise ValueError("values must not be empty")
    rank = math.ceil(q * len(ordered) / 100)
    return ordered[max(rank, 1) - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return the error-budget burn rate; ``0.0`` when ``total`` is zero."""
    target = _validate_target(slo_target)
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise ValueError("total must be a non-negative integer")
    if isinstance(errors, bool) or not isinstance(errors, int):
        raise ValueError("errors must be an integer")
    if not 0 <= errors <= total:
        raise ValueError("errors must be between 0 and total")
    if total == 0:
        return 0.0
    return (errors / total) / (1.0 - target)


@dataclass(frozen=True)
class WindowSummary:
    """Aggregates for one window; percentiles are ``None`` without traffic."""

    window: str
    count: int
    errors: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    error_rate: float
    burn_rate: float


class LatencyWindowTracker:
    """Bounded, time-sorted sample store with a lateness horizon."""

    def __init__(self, lateness_seconds: float = 0.0) -> None:
        self.lateness_seconds = _non_negative(lateness_seconds, "lateness_seconds")
        self._samples: list[tuple[float, float, bool]] = []
        self._watermark: float | None = None
        self.accepted = 0
        self.late_dropped = 0

    @property
    def watermark(self) -> float | None:
        """Newest timestamp seen so far, or ``None`` before any sample."""
        return self._watermark

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> bool:
        """Record one sample; return ``False`` when it is too late to keep."""
        ts = _finite_number(timestamp, "timestamp")
        latency = _non_negative(latency_ms, "latency_ms")
        if not isinstance(is_error, bool):
            raise TypeError("is_error must be a bool")
        if self._watermark is not None and ts < self._watermark - self.lateness_seconds:
            self.late_dropped += 1
            return False
        bisect.insort(self._samples, (ts, latency, is_error))
        self.accepted += 1
        if self._watermark is None or ts > self._watermark:
            self._watermark = ts
            self._prune()
        return True

    def _prune(self) -> None:
        # Samples at or before this cutoff can never fall inside a window.
        assert self._watermark is not None
        cutoff = self._watermark - MAX_WINDOW_SECONDS - self.lateness_seconds
        index = bisect.bisect_right(self._samples, (cutoff, math.inf))
        del self._samples[:index]

    def summarize(
        self,
        window: str,
        slo_target: float,
        now: float | None = None,
    ) -> WindowSummary:
        """Aggregate ``window`` ending at ``now`` (default: the watermark)."""
        if window not in WINDOW_SECONDS:
            raise ValueError(f"unknown window: {window!r}")
        target = _validate_target(slo_target)
        end_time = self._watermark if now is None else _finite_number(now, "now")
        if end_time is None:
            return WindowSummary(window, 0, 0, None, None, None, 0.0, 0.0)
        start_time = end_time - WINDOW_SECONDS[window]
        start = bisect.bisect_right(self._samples, (start_time, math.inf))
        end = bisect.bisect_right(self._samples, (end_time, math.inf))
        selected = self._samples[start:end]
        count = len(selected)
        errors = sum(1 for _, _, is_error in selected if is_error)
        if count == 0:
            return WindowSummary(window, 0, 0, None, None, None, 0.0, 0.0)
        latencies = [latency for _, latency, _ in selected]
        return WindowSummary(
            window=window,
            count=count,
            errors=errors,
            p50_ms=nearest_rank(latencies, 50),
            p95_ms=nearest_rank(latencies, 95),
            p99_ms=nearest_rank(latencies, 99),
            error_rate=errors / count,
            burn_rate=burn_rate(errors, count, target),
        )
