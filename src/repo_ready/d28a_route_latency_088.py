"""Exact route latency percentiles, timeout rates and sliding-window breaches.

A route sample is a timestamped latency observation::

    {"timestamp": 12.5, "latency_ms": 180.0, "timed_out": False}

``timestamp`` is a finite, non-negative number of seconds, ``latency_ms`` is a
finite, non-negative number of milliseconds and ``timed_out`` is an optional
bool (default ``False``).  Malformed records raise :class:`RouteLatencyError`
with the record index in the message; input values are never echoed.

Percentiles use the nearest-rank method: the p-th percentile of ``n`` sorted
values is the value at 1-based rank ``ceil(p / 100 * n)``.  The result is always
an observed sample, so it is exact and involves no interpolation.

All functions are pure and deterministic.  Output does not depend on input
ordering: samples are sorted by ``(timestamp, latency_ms, timed_out)``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "RouteLatencyError",
    "RouteSample",
    "LatencySummary",
    "WindowIndicator",
    "parse_samples",
    "percentile",
    "summarize",
    "sliding_window_indicators",
]


class RouteLatencyError(ValueError):
    """Raised when route latency input is malformed or out of range."""


@dataclass(frozen=True, order=True)
class RouteSample:
    """One validated latency observation."""

    timestamp: float
    latency_ms: float
    timed_out: bool = False


@dataclass(frozen=True)
class LatencySummary:
    """Summary statistics over a set of samples.

    Percentiles are ``None`` when there are no samples.  ``timeout_rate`` is
    ``0.0`` when there are no samples.
    """

    count: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    timeout_count: int
    timeout_rate: float


@dataclass(frozen=True)
class WindowIndicator:
    """Latency state of one sliding window ending at ``end_timestamp``.

    The window covers samples with ``end_timestamp - window_s < timestamp <=
    end_timestamp``.  ``breached`` is true when ``percentile_ms`` exceeds the
    threshold.
    """

    end_timestamp: float
    sample_count: int
    percentile_ms: float
    timeout_rate: float
    breached: bool


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_non_negative(value: object, field: str, index: int) -> float:
    if not _is_number(value):
        raise RouteLatencyError(f"sample {index}: {field} must be a number")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise RouteLatencyError(f"sample {index}: {field} must be finite")
    if number < 0:
        raise RouteLatencyError(f"sample {index}: {field} must be non-negative")
    return number


def parse_samples(records: Iterable[object]) -> tuple[RouteSample, ...]:
    """Validate raw mapping records and return them sorted deterministically.

    Each record must be a mapping with a ``timestamp`` and ``latency_ms``
    (finite, non-negative numbers) and an optional bool ``timed_out``.
    Unknown keys are rejected so typos do not silently drop data.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise RouteLatencyError("records must be an iterable of mappings")
    allowed = {"timestamp", "latency_ms", "timed_out"}
    samples: list[RouteSample] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise RouteLatencyError(f"sample {index}: record must be a mapping")
        unknown = set(record) - allowed
        if unknown:
            names = ", ".join(sorted(str(key) for key in unknown))
            raise RouteLatencyError(f"sample {index}: unknown field(s): {names}")
        for required in ("timestamp", "latency_ms"):
            if required not in record:
                raise RouteLatencyError(f"sample {index}: missing field {required}")
        timestamp = _finite_non_negative(record["timestamp"], "timestamp", index)
        latency = _finite_non_negative(record["latency_ms"], "latency_ms", index)
        timed_out = record.get("timed_out", False)
        if not isinstance(timed_out, bool):
            raise RouteLatencyError(f"sample {index}: timed_out must be a bool")
        samples.append(RouteSample(timestamp, latency, timed_out))
    return tuple(sorted(samples))


def _check_percentile(pct: object) -> float:
    if not _is_number(pct):
        raise RouteLatencyError("percentile must be a number")
    value = float(pct)  # type: ignore[arg-type]
    if not math.isfinite(value) or not 0 < value <= 100:
        raise RouteLatencyError("percentile must be in the range (0, 100]")
    return value


def percentile(values: Sequence[float], pct: float) -> float:
    """Return the exact nearest-rank ``pct``-th percentile of ``values``.

    Raises :class:`RouteLatencyError` for an empty sequence, a non-numeric or
    non-finite value, or ``pct`` outside ``(0, 100]``.
    """
    fraction = _check_percentile(pct)
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise RouteLatencyError("values must be a sequence of numbers")
    if len(values) == 0:
        raise RouteLatencyError("cannot compute a percentile of no values")
    ordered: list[float] = []
    for index, value in enumerate(values):
        if not _is_number(value) or not math.isfinite(value):
            raise RouteLatencyError(f"value {index} must be a finite number")
        ordered.append(float(value))
    ordered.sort()
    # ceil(p/100 * n) computed exactly from the decimal string of p to avoid
    # floating point drift (e.g. 95 / 100 * 20 must be exactly 19).
    rank = math.ceil(round(fraction * len(ordered) / 100, 9))
    rank = min(max(rank, 1), len(ordered))
    return ordered[rank - 1]


def _ensure_samples(samples: Iterable[object]) -> tuple[RouteSample, ...]:
    if isinstance(samples, (str, bytes, Mapping)) or not isinstance(samples, Iterable):
        raise RouteLatencyError("samples must be an iterable of RouteSample or mappings")
    materialized = list(samples)
    if all(isinstance(item, RouteSample) for item in materialized):
        return tuple(sorted(materialized))  # type: ignore[arg-type]
    return parse_samples(materialized)


def summarize(samples: Iterable[object]) -> LatencySummary:
    """Summarize latency percentiles and timeouts over ``samples``.

    ``samples`` may be :class:`RouteSample` objects or raw mapping records.
    """
    items = _ensure_samples(samples)
    if not items:
        return LatencySummary(0, None, None, None, 0, 0.0)
    latencies = [sample.latency_ms for sample in items]
    timeouts = sum(1 for sample in items if sample.timed_out)
    return LatencySummary(
        count=len(items),
        p50_ms=percentile(latencies, 50),
        p95_ms=percentile(latencies, 95),
        p99_ms=percentile(latencies, 99),
        timeout_count=timeouts,
        timeout_rate=timeouts / len(items),
    )


def sliding_window_indicators(
    samples: Iterable[object],
    *,
    window_s: float,
    threshold_ms: float,
    pct: float = 95,
) -> tuple[WindowIndicator, ...]:
    """Evaluate a sliding window ending at each distinct sample timestamp.

    For each distinct timestamp ``t`` (ascending), the window holds samples with
    ``t - window_s < timestamp <= t``.  The window is breached when its
    ``pct``-th percentile latency is greater than ``threshold_ms``.
    """
    if not _is_number(window_s) or not math.isfinite(window_s) or window_s <= 0:
        raise RouteLatencyError("window_s must be a finite number greater than 0")
    if not _is_number(threshold_ms) or not math.isfinite(threshold_ms) or threshold_ms < 0:
        raise RouteLatencyError("threshold_ms must be a finite number >= 0")
    fraction = _check_percentile(pct)
    items = _ensure_samples(samples)
    indicators: list[WindowIndicator] = []
    for end in sorted({sample.timestamp for sample in items}):
        start = end - window_s
        window = [s for s in items if start < s.timestamp <= end]
        latencies = [s.latency_ms for s in window]
        value = percentile(latencies, fraction)
        timeouts = sum(1 for s in window if s.timed_out)
        indicators.append(
            WindowIndicator(
                end_timestamp=end,
                sample_count=len(window),
                percentile_ms=value,
                timeout_rate=timeouts / len(window),
                breached=value > threshold_ms,
            )
        )
    return tuple(indicators)
