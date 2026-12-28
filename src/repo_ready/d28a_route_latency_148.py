"""Exact route latency percentiles, timeout rates and sliding-window breaches.

Variant d28a-148.  Pure standard-library code with no I/O and no side effects.

Each sample is a mapping with a ``timestamp_s`` (finite, non-negative number of
seconds), a ``latency_ms`` (finite, non-negative number of milliseconds) and an
optional ``timed_out`` boolean (default ``False``)::

    {"timestamp_s": 12.5, "latency_ms": 240.0, "timed_out": False}

Percentiles use the exact nearest-rank method: for ``n`` sorted values the
``p``-th percentile is the value at 1-based rank ``ceil(p / 100 * n)``.  No
interpolation is performed, so every reported percentile is one of the input
latencies.

Malformed samples raise :class:`RouteLatencyError` with the sample index in the
message; input values are never echoed.  All outputs are independent of the
order of the input samples.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "LatencySample",
    "LatencySummary",
    "RouteLatencyError",
    "WindowBreach",
    "nearest_rank_percentile",
    "parse_samples",
    "sliding_window_breaches",
    "summarize_latency",
    "timeout_rate",
]


class RouteLatencyError(ValueError):
    """Raised when route latency input is malformed or out of range."""


@dataclass(frozen=True)
class LatencySample:
    """One validated route latency observation."""

    timestamp_s: float
    latency_ms: float
    timed_out: bool = False


@dataclass(frozen=True)
class LatencySummary:
    """Latency percentiles and timeout statistics.

    Percentile fields are ``None`` when there are no samples.
    """

    count: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    timeout_count: int
    timeout_rate: float


@dataclass(frozen=True)
class WindowBreach:
    """Latency and timeout statistics for one sliding window.

    The window covers samples with ``window_start_s <= timestamp_s <
    window_start_s + window_s``.  ``breached`` is true when the window's
    ``percentile`` latency exceeds the threshold.
    """

    window_start_s: float
    sample_count: int
    percentile: float
    percentile_latency_ms: float
    timeout_rate: float
    breached: bool


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_non_negative(value: object, field: str, index: int) -> float:
    if not _is_real_number(value):
        raise RouteLatencyError(f"sample {index}: {field} must be a number")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise RouteLatencyError(f"sample {index}: {field} must be finite")
    if number < 0:
        raise RouteLatencyError(f"sample {index}: {field} must be non-negative")
    return number


def _validate_percentile(percentile: object) -> float:
    if not _is_real_number(percentile):
        raise RouteLatencyError("percentile must be a number")
    value = float(percentile)  # type: ignore[arg-type]
    if not math.isfinite(value) or not 0 < value <= 100:
        raise RouteLatencyError("percentile must be in the range (0, 100]")
    return value


def _validate_positive(value: object, field: str) -> float:
    if not _is_real_number(value):
        raise RouteLatencyError(f"{field} must be a number")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number) or number <= 0:
        raise RouteLatencyError(f"{field} must be a finite positive number")
    return number


def parse_samples(records: Iterable[object]) -> tuple[LatencySample, ...]:
    """Validate raw mapping records and return samples sorted deterministically.

    Samples are ordered by ``(timestamp_s, latency_ms, timed_out)``.
    Raises :class:`RouteLatencyError` for a non-iterable input, a non-mapping
    record, missing or unknown keys, wrong value types, non-finite or negative
    numbers, or a non-boolean ``timed_out``.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise RouteLatencyError("samples must be an iterable of mappings")

    allowed = {"timestamp_s", "latency_ms", "timed_out"}
    required = {"timestamp_s", "latency_ms"}
    parsed: list[LatencySample] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise RouteLatencyError(f"sample {index}: must be a mapping")
        keys = set(record.keys())
        missing = required - keys
        if missing:
            raise RouteLatencyError(
                f"sample {index}: missing required field(s) {sorted(missing)}"
            )
        unknown = keys - allowed
        if unknown:
            raise RouteLatencyError(
                f"sample {index}: unknown field(s) {sorted(str(k) for k in unknown)}"
            )
        timestamp = _finite_non_negative(record["timestamp_s"], "timestamp_s", index)
        latency = _finite_non_negative(record["latency_ms"], "latency_ms", index)
        timed_out = record.get("timed_out", False)
        if not isinstance(timed_out, bool):
            raise RouteLatencyError(f"sample {index}: timed_out must be a boolean")
        parsed.append(LatencySample(timestamp, latency, timed_out))

    parsed.sort(key=lambda s: (s.timestamp_s, s.latency_ms, s.timed_out))
    return tuple(parsed)


def nearest_rank_percentile(values: Sequence[float], percentile: float) -> float:
    """Return the exact nearest-rank percentile of ``values``.

    ``values`` must be a non-empty sequence of finite numbers and
    ``percentile`` must lie in ``(0, 100]``.  The result is one of the input
    values.
    """
    p = _validate_percentile(percentile)
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise RouteLatencyError("values must be a sequence of numbers")
    if len(values) == 0:
        raise RouteLatencyError("values must not be empty")
    for index, value in enumerate(values):
        if not _is_real_number(value) or not math.isfinite(float(value)):
            raise RouteLatencyError(f"value {index} must be a finite number")
    ordered = sorted(float(v) for v in values)
    # Integer arithmetic avoids float error such as 0.29 * 100 -> 28.999...
    rank = max(1, math.ceil(round(p * len(ordered) / 100.0, 9)))
    return ordered[min(rank, len(ordered)) - 1]


def timeout_rate(samples: Iterable[LatencySample]) -> float:
    """Return the fraction of samples that timed out (``0.0`` when empty)."""
    total = 0
    timed_out = 0
    for sample in samples:
        total += 1
        if sample.timed_out:
            timed_out += 1
    return timed_out / total if total else 0.0


def summarize_latency(samples: Iterable[LatencySample]) -> LatencySummary:
    """Summarise samples with exact p50, p95 and p99 latency and timeout rate."""
    materialised = list(samples)
    for index, sample in enumerate(materialised):
        if not isinstance(sample, LatencySample):
            raise RouteLatencyError(f"sample {index}: must be a LatencySample")
    latencies = [s.latency_ms for s in materialised]
    timeouts = sum(1 for s in materialised if s.timed_out)
    if not latencies:
        return LatencySummary(0, None, None, None, 0, 0.0)
    return LatencySummary(
        count=len(latencies),
        p50_ms=nearest_rank_percentile(latencies, 50),
        p95_ms=nearest_rank_percentile(latencies, 95),
        p99_ms=nearest_rank_percentile(latencies, 99),
        timeout_count=timeouts,
        timeout_rate=timeouts / len(latencies),
    )


def sliding_window_breaches(
    samples: Iterable[LatencySample],
    *,
    window_s: float,
    threshold_ms: float,
    percentile: float = 95.0,
    min_samples: int = 1,
) -> tuple[WindowBreach, ...]:
    """Evaluate fixed-width sliding windows and flag latency breaches.

    A window is anchored at each distinct sample timestamp ``t`` and covers
    samples with ``t <= timestamp_s < t + window_s``.  Windows holding fewer
    than ``min_samples`` samples are skipped.  A window is ``breached`` when its
    nearest-rank ``percentile`` latency is strictly greater than
    ``threshold_ms``.  Results are sorted by ``window_start_s``.
    """
    width = _validate_positive(window_s, "window_s")
    threshold = _validate_positive(threshold_ms, "threshold_ms")
    p = _validate_percentile(percentile)
    if not isinstance(min_samples, int) or isinstance(min_samples, bool) or min_samples < 1:
        raise RouteLatencyError("min_samples must be an integer >= 1")

    materialised = list(samples)
    for index, sample in enumerate(materialised):
        if not isinstance(sample, LatencySample):
            raise RouteLatencyError(f"sample {index}: must be a LatencySample")
    ordered = sorted(
        materialised, key=lambda s: (s.timestamp_s, s.latency_ms, s.timed_out)
    )
    starts = sorted({s.timestamp_s for s in ordered})

    breaches: list[WindowBreach] = []
    for start in starts:
        end = start + width
        window = [s for s in ordered if start <= s.timestamp_s < end]
        if len(window) < min_samples:
            continue
        value = nearest_rank_percentile([s.latency_ms for s in window], p)
        breaches.append(
            WindowBreach(
                window_start_s=start,
                sample_count=len(window),
                percentile=p,
                percentile_latency_ms=value,
                timeout_rate=timeout_rate(window),
                breached=value > threshold,
            )
        )
    return tuple(breaches)
