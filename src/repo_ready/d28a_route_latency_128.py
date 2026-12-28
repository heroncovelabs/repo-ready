"""Route latency percentiles, timeout rates and sliding-window breaches.

This module (variant d28a-128) works on timestamped latency samples:

- :func:`nearest_rank_percentile` picks an exact percentile using the
  nearest-rank method, so the result is always one of the observed latencies.
- :func:`summarize` reports p50/p95/p99 latency, the timeout count and rate.
- :func:`sliding_window_breaches` slides a half-open window ``[start, start +
  window_s)`` across the samples and flags windows whose percentile latency
  exceeds a threshold.

Samples may be :class:`Sample` instances or mappings with the keys
``timestamp``, ``latency_ms`` and an optional ``timed_out`` (default ``False``).
Malformed input raises :class:`TypeError` or :class:`ValueError` with the
offending record index in the message.  The module uses only the standard
library, has no side effects, and every output is sorted deterministically.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "LatencySummary",
    "Sample",
    "WindowBreach",
    "coerce_samples",
    "nearest_rank_percentile",
    "sliding_window_breaches",
    "summarize",
]

_RECORD_KEYS = frozenset({"timestamp", "latency_ms", "timed_out"})


def _check_real(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return value


def _check_non_negative(value: object, field: str) -> float:
    checked = _check_real(value, field)
    if checked < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return checked


@dataclass(frozen=True, order=True)
class Sample:
    """One latency measurement taken at ``timestamp`` (seconds).

    ``timestamp`` and ``latency_ms`` must be finite and non-negative.
    ``timed_out`` marks requests that hit the timeout.
    """

    timestamp: float
    latency_ms: float
    timed_out: bool = False

    def __post_init__(self) -> None:
        _check_non_negative(self.timestamp, "timestamp")
        _check_non_negative(self.latency_ms, "latency_ms")
        if not isinstance(self.timed_out, bool):
            raise TypeError(f"timed_out must be a bool, got {type(self.timed_out).__name__}")


@dataclass(frozen=True)
class LatencySummary:
    """Latency percentiles and timeout statistics for a set of samples.

    Percentile fields and ``timeout_rate`` are ``None`` when there are no
    samples, because the values are undefined.
    """

    count: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    timeout_count: int
    timeout_rate: float | None


@dataclass(frozen=True)
class WindowBreach:
    """Percentile latency of one sliding window and whether it breaches.

    The window covers ``[start, end)`` in seconds and holds ``count`` samples.
    ``breached`` is true when ``percentile_ms`` is greater than the threshold.
    """

    start: float
    end: float
    count: int
    percentile_ms: float
    breached: bool


def coerce_samples(records: Iterable[Sample | Mapping[str, Any]]) -> tuple[Sample, ...]:
    """Validate ``records`` and return them as :class:`Sample` objects.

    The result is sorted by ``(timestamp, latency_ms, timed_out)``, so the
    output does not depend on the input order.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of Sample or mapping objects")
    converted: list[Sample] = []
    for index, record in enumerate(records):
        try:
            converted.append(_coerce_one(record))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
    return tuple(sorted(converted, key=lambda s: (s.timestamp, s.latency_ms, s.timed_out)))


def _coerce_one(record: object) -> Sample:
    if isinstance(record, Sample):
        return record
    if not isinstance(record, Mapping):
        raise TypeError(f"must be a Sample or mapping, got {type(record).__name__}")
    unknown = set(record) - _RECORD_KEYS
    if unknown:
        raise ValueError(f"unknown keys: {', '.join(sorted(map(str, unknown)))}")
    for key in ("timestamp", "latency_ms"):
        if key not in record:
            raise ValueError(f"missing key {key!r}")
    return Sample(
        timestamp=record["timestamp"],
        latency_ms=record["latency_ms"],
        timed_out=record.get("timed_out", False),
    )


def nearest_rank_percentile(sorted_values: Iterable[float], percentile: float) -> float:
    """Return the nearest-rank ``percentile`` of already sorted values.

    The rank is ``ceil(percentile / 100 * n)`` computed with exact fractions,
    so boundary cases such as 50% of 4 values (rank 2) are not affected by
    floating point error.  ``percentile`` must satisfy ``0 < percentile <= 100``.
    """
    _check_real(percentile, "percentile")
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    values = list(sorted_values)
    if not values:
        raise ValueError("cannot take a percentile of an empty sequence")
    for i, value in enumerate(values):
        _check_non_negative(value, f"value {i}")
    if any(values[i] > values[i + 1] for i in range(len(values) - 1)):
        raise ValueError("values must be sorted in ascending order")
    rank = math.ceil(Fraction(percentile) * len(values) / 100)
    return values[rank - 1]


def summarize(records: Iterable[Sample | Mapping[str, Any]]) -> LatencySummary:
    """Compute p50/p95/p99 latency and the timeout rate for ``records``.

    An empty input gives ``count=0`` and ``None`` for every undefined field.
    """
    samples = coerce_samples(records)
    timeout_count = sum(1 for s in samples if s.timed_out)
    if not samples:
        return LatencySummary(0, None, None, None, 0, None)
    latencies = sorted(s.latency_ms for s in samples)
    return LatencySummary(
        count=len(samples),
        p50_ms=nearest_rank_percentile(latencies, 50),
        p95_ms=nearest_rank_percentile(latencies, 95),
        p99_ms=nearest_rank_percentile(latencies, 99),
        timeout_count=timeout_count,
        timeout_rate=timeout_count / len(samples),
    )


def sliding_window_breaches(
    records: Iterable[Sample | Mapping[str, Any]],
    *,
    window_s: float,
    threshold_ms: float,
    percentile: float = 95,
    min_samples: int = 1,
) -> tuple[WindowBreach, ...]:
    """Flag sliding windows whose ``percentile`` latency exceeds ``threshold_ms``.

    A window starts at each distinct sample timestamp and covers the half-open
    interval ``[start, start + window_s)``.  Only windows that hold at least
    ``min_samples`` samples are reported.  The result is sorted by ``start``.
    Breach means ``percentile_ms > threshold_ms``, so a latency equal to the
    threshold is not a breach.
    """
    samples = coerce_samples(records)
    _check_real(window_s, "window_s")
    if window_s <= 0:
        raise ValueError(f"window_s must be positive, got {window_s!r}")
    _check_non_negative(threshold_ms, "threshold_ms")
    _check_real(percentile, "percentile")
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int):
        raise TypeError(f"min_samples must be an int, got {type(min_samples).__name__}")
    if min_samples < 1:
        raise ValueError(f"min_samples must be at least 1, got {min_samples!r}")

    breaches: list[WindowBreach] = []
    for start in sorted({s.timestamp for s in samples}):
        end = start + window_s
        latencies = sorted(s.latency_ms for s in samples if start <= s.timestamp < end)
        if len(latencies) < min_samples:
            continue
        value = nearest_rank_percentile(latencies, percentile)
        breaches.append(
            WindowBreach(
                start=start,
                end=end,
                count=len(latencies),
                percentile_ms=value,
                breached=value > threshold_ms,
            )
        )
    return tuple(breaches)
