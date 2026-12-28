"""Exact route latency percentiles, timeout rates and sliding-window breaches.

Each raw record is a mapping with a ``timestamp_s`` (finite, non-negative
number of seconds), a ``latency_ms`` (finite, non-negative number of
milliseconds) and an optional ``timed_out`` boolean (default ``False``)::

    {"timestamp_s": 12.5, "latency_ms": 180.0, "timed_out": False}

Percentiles use the nearest-rank method, so every reported percentile is an
actual observed latency rather than an interpolated value.  Timed-out samples
count towards percentiles with their recorded latency.  Malformed records
raise :class:`RouteLatencyError` naming the offending record index and field;
input values are never echoed into error messages.  All results are
independent of input ordering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


class RouteLatencyError(ValueError):
    """Raised when samples or analysis parameters are invalid."""


@dataclass(frozen=True)
class LatencySample:
    """One validated request observation."""

    timestamp_s: float
    latency_ms: float
    timed_out: bool = False


@dataclass(frozen=True)
class LatencySummary:
    """Aggregate statistics over a set of samples.

    Percentiles are ``None`` when there are no samples.
    """

    count: int
    timeout_count: int
    timeout_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


@dataclass(frozen=True)
class WindowIndicator:
    """Breach indicator for the window ``(end_s - window_s, end_s]``.

    A window with fewer than ``min_samples`` samples never breaches.
    """

    end_s: float
    sample_count: int
    p95_ms: float
    timeout_rate: float
    latency_breached: bool
    timeout_breached: bool

    @property
    def breached(self) -> bool:
        return self.latency_breached or self.timeout_breached


@dataclass(frozen=True)
class RouteLatencyReport:
    """Result of :func:`analyze_route_latency`; windows are sorted by ``end_s``."""

    summary: LatencySummary
    windows: tuple[WindowIndicator, ...]

    @property
    def breach_count(self) -> int:
        return sum(1 for window in self.windows if window.breached)


def _require_number(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RouteLatencyError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise RouteLatencyError(f"{label} must be finite")
    if positive and number <= 0:
        raise RouteLatencyError(f"{label} must be positive")
    if number < 0:
        raise RouteLatencyError(f"{label} must be non-negative")
    return number


def parse_samples(records: Sequence[Mapping[str, Any]]) -> tuple[LatencySample, ...]:
    """Validate raw ``records`` and return samples sorted by time, then latency."""
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise RouteLatencyError("records must be a sequence of mappings")
    samples = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise RouteLatencyError(f"record {index} must be a mapping")
        for key in ("timestamp_s", "latency_ms"):
            if key not in record:
                raise RouteLatencyError(f"record {index} is missing {key}")
        timed_out = record.get("timed_out", False)
        if not isinstance(timed_out, bool):
            raise RouteLatencyError(f"record {index} timed_out must be a boolean")
        samples.append(
            LatencySample(
                timestamp_s=_require_number(record["timestamp_s"], f"record {index} timestamp_s"),
                latency_ms=_require_number(record["latency_ms"], f"record {index} latency_ms"),
                timed_out=timed_out,
            )
        )
    return tuple(sorted(samples, key=_sample_key))


def _sample_key(sample: LatencySample) -> tuple[float, float, bool]:
    return (sample.timestamp_s, sample.latency_ms, sample.timed_out)


def percentile(values: Sequence[float], q: float) -> float:
    """Return the nearest-rank ``q``-th percentile (``0 < q <= 100``) of ``values``."""
    q = _require_number(q, "q", positive=True)
    if q > 100:
        raise RouteLatencyError("q must be at most 100")
    if not values:
        raise RouteLatencyError("values must not be empty")
    ordered = sorted(values)
    rank = math.ceil(q * len(ordered) / 100)
    return ordered[rank - 1]


def summarize(samples: Sequence[LatencySample]) -> LatencySummary:
    """Compute count, timeout rate and p50/p95/p99 over ``samples``."""
    if not samples:
        return LatencySummary(0, 0, 0.0, None, None, None)
    latencies = [sample.latency_ms for sample in samples]
    timeouts = sum(1 for sample in samples if sample.timed_out)
    return LatencySummary(
        count=len(samples),
        timeout_count=timeouts,
        timeout_rate=timeouts / len(samples),
        p50_ms=percentile(latencies, 50),
        p95_ms=percentile(latencies, 95),
        p99_ms=percentile(latencies, 99),
    )


def sliding_windows(
    samples: Sequence[LatencySample],
    *,
    window_s: float,
    p95_threshold_ms: float,
    max_timeout_rate: float = 1.0,
    min_samples: int = 1,
) -> tuple[WindowIndicator, ...]:
    """Evaluate one trailing window per distinct sample timestamp.

    A window breaches on latency when its p95 is strictly above
    ``p95_threshold_ms`` and on timeouts when its timeout rate is strictly
    above ``max_timeout_rate``.
    """
    window_s = _require_number(window_s, "window_s", positive=True)
    p95_threshold_ms = _require_number(p95_threshold_ms, "p95_threshold_ms")
    max_timeout_rate = _require_number(max_timeout_rate, "max_timeout_rate")
    if max_timeout_rate > 1:
        raise RouteLatencyError("max_timeout_rate must be at most 1")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise RouteLatencyError("min_samples must be a positive integer")

    ordered = sorted(samples, key=_sample_key)
    windows = []
    start = 0
    for end, sample in enumerate(ordered):
        is_last_at_timestamp = (
            end + 1 == len(ordered) or ordered[end + 1].timestamp_s != sample.timestamp_s
        )
        if not is_last_at_timestamp:
            continue
        while sample.timestamp_s - ordered[start].timestamp_s >= window_s:
            start += 1
        window = ordered[start : end + 1]
        p95 = percentile([s.latency_ms for s in window], 95)
        timeout_rate = sum(1 for s in window if s.timed_out) / len(window)
        enough = len(window) >= min_samples
        windows.append(
            WindowIndicator(
                end_s=sample.timestamp_s,
                sample_count=len(window),
                p95_ms=p95,
                timeout_rate=timeout_rate,
                latency_breached=enough and p95 > p95_threshold_ms,
                timeout_breached=enough and timeout_rate > max_timeout_rate,
            )
        )
    return tuple(windows)


def analyze_route_latency(
    records: Sequence[Mapping[str, Any]],
    *,
    window_s: float,
    p95_threshold_ms: float,
    max_timeout_rate: float = 1.0,
    min_samples: int = 1,
) -> RouteLatencyReport:
    """Validate ``records`` and report overall statistics plus window indicators."""
    samples = parse_samples(records)
    return RouteLatencyReport(
        summary=summarize(samples),
        windows=sliding_windows(
            samples,
            window_s=window_s,
            p95_threshold_ms=p95_threshold_ms,
            max_timeout_rate=max_timeout_rate,
            min_samples=min_samples,
        ),
    )
