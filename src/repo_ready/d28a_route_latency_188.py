"""Route latency percentiles, timeout rates and sliding-window breach checks.

Samples are mappings with three keys::

    {"timestamp_s": 12.5, "latency_ms": 180.0, "timed_out": False}

``timestamp_s`` is a finite number of seconds, ``latency_ms`` is a finite,
non-negative number of milliseconds and ``timed_out`` is a boolean.  Malformed
samples raise :class:`RouteLatencyError`; error messages name the offending
field and index but never echo the input value.

Percentiles use the nearest-rank method, computed with exact rational
arithmetic: for ``n`` sorted values the ``p``-th percentile is the value at
1-based rank ``ceil(p * n / 100)``.  Empty input yields ``None`` percentiles
and a zero timeout rate.  All functions are pure and deterministic; output
does not depend on the order of the input samples.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "RouteLatencyError",
    "LatencySample",
    "LatencyReport",
    "WindowBreach",
    "parse_samples",
    "nearest_rank_percentile",
    "timeout_rate",
    "summarize_latency",
    "sliding_window_breaches",
]


class RouteLatencyError(ValueError):
    """Raised when route latency input is malformed or out of range."""


@dataclass(frozen=True)
class LatencySample:
    """One timestamped route latency observation."""

    timestamp_s: float
    latency_ms: float
    timed_out: bool


@dataclass(frozen=True)
class LatencyReport:
    """Summary statistics for a set of samples."""

    sample_count: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    timeout_count: int
    timeout_rate: float


@dataclass(frozen=True)
class WindowBreach:
    """Latency and timeout statistics for one sliding window ``[start_s, end_s)``."""

    start_s: float
    end_s: float
    sample_count: int
    p95_ms: float | None
    timeout_rate: float
    breached: bool


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_number(value: Any, field: str, index: int) -> float:
    if not _is_real(value):
        raise RouteLatencyError(f"sample {index}: '{field}' must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise RouteLatencyError(f"sample {index}: '{field}' must be finite")
    return number


def _parse_sample(record: Any, index: int) -> LatencySample:
    if not isinstance(record, Mapping):
        raise RouteLatencyError(f"sample {index}: must be a mapping")
    missing = [key for key in ("timestamp_s", "latency_ms", "timed_out") if key not in record]
    if missing:
        raise RouteLatencyError(f"sample {index}: missing field '{missing[0]}'")
    timestamp = _finite_number(record["timestamp_s"], "timestamp_s", index)
    latency = _finite_number(record["latency_ms"], "latency_ms", index)
    if latency < 0:
        raise RouteLatencyError(f"sample {index}: 'latency_ms' must be non-negative")
    timed_out = record["timed_out"]
    if not isinstance(timed_out, bool):
        raise RouteLatencyError(f"sample {index}: 'timed_out' must be a boolean")
    return LatencySample(timestamp_s=timestamp, latency_ms=latency, timed_out=timed_out)


def parse_samples(records: Sequence[Mapping[str, Any]]) -> tuple[LatencySample, ...]:
    """Validate raw records and return them sorted by ``(timestamp_s, latency_ms, timed_out)``."""
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise RouteLatencyError("samples must be a sequence of mappings")
    parsed = [_parse_sample(record, index) for index, record in enumerate(records)]
    return tuple(sorted(parsed, key=lambda s: (s.timestamp_s, s.latency_ms, s.timed_out)))


def _validate_percentile(percentile: Any) -> Fraction:
    if not _is_real(percentile) or not math.isfinite(float(percentile)):
        raise RouteLatencyError("percentile must be a finite number")
    value = Fraction(float(percentile))
    if not 0 < value <= 100:
        raise RouteLatencyError("percentile must be in the range (0, 100]")
    return value


def nearest_rank_percentile(latencies_ms: Sequence[float], percentile: float) -> float | None:
    """Return the nearest-rank ``percentile`` of ``latencies_ms``; ``None`` when empty."""
    value = _validate_percentile(percentile)
    if isinstance(latencies_ms, (str, bytes)) or not isinstance(latencies_ms, Sequence):
        raise RouteLatencyError("latencies_ms must be a sequence of numbers")
    values = []
    for index, item in enumerate(latencies_ms):
        number = _finite_number(item, "latency_ms", index)
        if number < 0:
            raise RouteLatencyError(f"latency {index}: must be non-negative")
        values.append(number)
    if not values:
        return None
    values.sort()
    rank = math.ceil(value * len(values) / 100)
    return values[max(rank, 1) - 1]


def timeout_rate(samples: Sequence[LatencySample]) -> float:
    """Fraction of samples that timed out; ``0.0`` for empty input."""
    if not samples:
        return 0.0
    return sum(1 for s in samples if s.timed_out) / len(samples)


def summarize_latency(samples: Sequence[LatencySample]) -> LatencyReport:
    """Compute p50/p95/p99 latency and timeout statistics for ``samples``."""
    latencies = [s.latency_ms for s in samples]
    timeouts = sum(1 for s in samples if s.timed_out)
    return LatencyReport(
        sample_count=len(samples),
        p50_ms=nearest_rank_percentile(latencies, 50),
        p95_ms=nearest_rank_percentile(latencies, 95),
        p99_ms=nearest_rank_percentile(latencies, 99),
        timeout_count=timeouts,
        timeout_rate=timeout_rate(samples),
    )


def _validate_positive(value: Any, field: str) -> float:
    if not _is_real(value):
        raise RouteLatencyError(f"'{field}' must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise RouteLatencyError(f"'{field}' must be a finite positive number")
    return number


def _validate_non_negative(value: Any, field: str) -> float:
    if not _is_real(value):
        raise RouteLatencyError(f"'{field}' must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise RouteLatencyError(f"'{field}' must be a finite non-negative number")
    return number


def sliding_window_breaches(
    samples: Sequence[LatencySample],
    *,
    window_s: float,
    p95_threshold_ms: float,
    max_timeout_rate: float = 1.0,
) -> tuple[WindowBreach, ...]:
    """Evaluate a window of ``window_s`` seconds starting at each distinct sample timestamp.

    A window ``[start, start + window_s)`` is flagged ``breached`` when its p95
    latency exceeds ``p95_threshold_ms`` or its timeout rate exceeds
    ``max_timeout_rate``.  Windows are returned in ascending start order.
    Samples are assumed to come from :func:`parse_samples`; each element must
    be a :class:`LatencySample`.
    """
    width = _validate_positive(window_s, "window_s")
    threshold = _validate_non_negative(p95_threshold_ms, "p95_threshold_ms")
    max_rate = _validate_non_negative(max_timeout_rate, "max_timeout_rate")
    if max_rate > 1:
        raise RouteLatencyError("'max_timeout_rate' must be at most 1")
    for index, sample in enumerate(samples):
        if not isinstance(sample, LatencySample):
            raise RouteLatencyError(f"sample {index}: must be a LatencySample")

    ordered = sorted(samples, key=lambda s: (s.timestamp_s, s.latency_ms, s.timed_out))
    starts = sorted({s.timestamp_s for s in ordered})
    breaches: list[WindowBreach] = []
    for start in starts:
        end = start + width
        window = [s for s in ordered if start <= s.timestamp_s < end]
        p95 = nearest_rank_percentile([s.latency_ms for s in window], 95)
        rate = timeout_rate(window)
        breached = (p95 is not None and p95 > threshold) or rate > max_rate
        breaches.append(
            WindowBreach(
                start_s=start,
                end_s=end,
                sample_count=len(window),
                p95_ms=p95,
                timeout_rate=rate,
                breached=breached,
            )
        )
    return tuple(breaches)
