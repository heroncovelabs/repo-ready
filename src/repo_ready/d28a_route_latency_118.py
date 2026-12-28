"""Exact route latency percentiles, timeout rates and sliding-window breaches.

Variant d28a-118.  A route latency sample is a timestamped observation::

    {"timestamp_s": 12.5, "latency_ms": 180.0, "timed_out": False}

``timestamp_s`` and ``latency_ms`` must be finite, non-negative real numbers
(booleans are rejected) and the optional ``timed_out`` flag must be a bool.
Malformed records raise :class:`RouteLatencyError` naming the offending record
index and field; input values are never echoed into error messages.

Percentiles use the nearest-rank method, so every reported p50/p95/p99 is an
exact observed latency rather than an interpolated value.  Timed-out samples
count towards the percentiles with their recorded latency and towards the
timeout rate.  All results are independent of input ordering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LatencySample",
    "LatencySummary",
    "RouteLatencyError",
    "WindowStatus",
    "nearest_rank_percentile",
    "parse_samples",
    "sliding_window_breaches",
    "summarize_latency",
]

_KNOWN_FIELDS = frozenset({"timestamp_s", "latency_ms", "timed_out"})


class RouteLatencyError(ValueError):
    """Raised when latency samples or analysis parameters are invalid."""


def _require_non_negative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RouteLatencyError(f"{name} must be a real number")
    if not math.isfinite(value) or value < 0:
        raise RouteLatencyError(f"{name} must be finite and non-negative")
    return float(value)


@dataclass(frozen=True, order=True)
class LatencySample:
    """One validated latency observation; ordering is by timestamp first."""

    timestamp_s: float
    latency_ms: float
    timed_out: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "timestamp_s", _require_non_negative(self.timestamp_s, "timestamp_s")
        )
        object.__setattr__(
            self, "latency_ms", _require_non_negative(self.latency_ms, "latency_ms")
        )
        if not isinstance(self.timed_out, bool):
            raise RouteLatencyError("timed_out must be a bool")


@dataclass(frozen=True)
class LatencySummary:
    """Aggregate statistics over a set of samples.

    Percentiles are ``None`` when there are no samples; the timeout rate of an
    empty set is ``0.0``.
    """

    count: int
    timeout_count: int
    timeout_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


@dataclass(frozen=True)
class WindowStatus:
    """Statistics for the trailing window ``(start_s, end_s]``."""

    start_s: float
    end_s: float
    count: int
    p95_ms: float
    timeout_rate: float
    breached: bool


def parse_samples(records: Sequence[Mapping[str, Any]]) -> tuple[LatencySample, ...]:
    """Validate raw mappings and return samples sorted by timestamp.

    Raises :class:`RouteLatencyError` for a non-sequence input, a non-mapping
    record, a missing or unknown field, or an invalid field value.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise RouteLatencyError("records must be a sequence of mappings")
    samples = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise RouteLatencyError(f"record {index} must be a mapping")
        missing = sorted({"timestamp_s", "latency_ms"} - record.keys())
        if missing:
            raise RouteLatencyError(f"record {index} is missing field {missing[0]}")
        if not record.keys() <= _KNOWN_FIELDS:
            raise RouteLatencyError(f"record {index} has unknown fields")
        try:
            samples.append(
                LatencySample(
                    record["timestamp_s"],
                    record["latency_ms"],
                    record.get("timed_out", False),
                )
            )
        except RouteLatencyError as exc:
            raise RouteLatencyError(f"record {index}: {exc}") from None
    return tuple(sorted(samples))


def nearest_rank_percentile(values: Sequence[float], pct: float) -> float:
    """Return the nearest-rank ``pct`` percentile of non-empty ``values``.

    ``pct`` must lie in ``(0, 100]``; the result is always one of ``values``.
    """
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        raise RouteLatencyError("pct must be a real number")
    if not 0 < pct <= 100:
        raise RouteLatencyError("pct must be in (0, 100]")
    if not values:
        raise RouteLatencyError("values must not be empty")
    ordered = sorted(values)
    rank = max(1, math.ceil(pct * len(ordered) / 100))
    return ordered[rank - 1]


def _check_samples(samples: Sequence[LatencySample]) -> None:
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise RouteLatencyError("samples must be a sequence of LatencySample")
    for index, sample in enumerate(samples):
        if not isinstance(sample, LatencySample):
            raise RouteLatencyError(f"sample {index} must be a LatencySample")


def summarize_latency(samples: Sequence[LatencySample]) -> LatencySummary:
    """Compute exact p50/p95/p99 latencies and the timeout rate of ``samples``."""
    _check_samples(samples)
    count = len(samples)
    timeout_count = sum(1 for sample in samples if sample.timed_out)
    if count == 0:
        return LatencySummary(0, 0, 0.0, None, None, None)
    latencies = [sample.latency_ms for sample in samples]
    return LatencySummary(
        count=count,
        timeout_count=timeout_count,
        timeout_rate=timeout_count / count,
        p50_ms=nearest_rank_percentile(latencies, 50),
        p95_ms=nearest_rank_percentile(latencies, 95),
        p99_ms=nearest_rank_percentile(latencies, 99),
    )


def sliding_window_breaches(
    samples: Sequence[LatencySample],
    *,
    window_s: float,
    p95_threshold_ms: float,
    max_timeout_rate: float = 1.0,
    min_samples: int = 1,
) -> tuple[WindowStatus, ...]:
    """Evaluate a trailing window ending at each distinct sample timestamp.

    The window ending at ``t`` holds the samples with timestamps in
    ``(t - window_s, t]``.  It is breached when it holds at least
    ``min_samples`` samples and either its p95 latency exceeds
    ``p95_threshold_ms`` or its timeout rate exceeds ``max_timeout_rate``.
    Windows are returned in ascending ``end_s`` order.
    """
    _check_samples(samples)
    if isinstance(window_s, bool) or not isinstance(window_s, (int, float)):
        raise RouteLatencyError("window_s must be a real number")
    if not math.isfinite(window_s) or window_s <= 0:
        raise RouteLatencyError("window_s must be finite and positive")
    threshold = _require_non_negative(p95_threshold_ms, "p95_threshold_ms")
    max_rate = _require_non_negative(max_timeout_rate, "max_timeout_rate")
    if max_rate > 1:
        raise RouteLatencyError("max_timeout_rate must be at most 1")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise RouteLatencyError("min_samples must be a positive integer")

    ordered = sorted(samples)
    windows = []
    start_index = 0
    for end_index, sample in enumerate(ordered):
        is_last_at_timestamp = (
            end_index + 1 == len(ordered)
            or ordered[end_index + 1].timestamp_s != sample.timestamp_s
        )
        if not is_last_at_timestamp:
            continue
        end_s = sample.timestamp_s
        start_s = end_s - window_s
        while start_index < end_index and ordered[start_index].timestamp_s <= start_s:
            start_index += 1
        window = ordered[start_index : end_index + 1]
        p95_ms = nearest_rank_percentile([s.latency_ms for s in window], 95)
        timeout_rate = sum(1 for s in window if s.timed_out) / len(window)
        breached = len(window) >= min_samples and (
            p95_ms > threshold or timeout_rate > max_rate
        )
        windows.append(
            WindowStatus(start_s, end_s, len(window), p95_ms, timeout_rate, breached)
        )
    return tuple(windows)
