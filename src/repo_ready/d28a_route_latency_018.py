"""Exact route latency percentiles, timeout rates and sliding-window breaches.

Input is a sequence of timestamped samples.  Each sample is either a
:class:`LatencySample` or a mapping with the keys::

    {"timestamp_s": 12.5, "latency_ms": 180.0, "timed_out": False}

``timed_out`` is optional and defaults to ``False``.  ``timestamp_s`` and
``latency_ms`` must be finite, non-negative real numbers (``bool`` is rejected).

Percentiles use the nearest-rank method on the sorted latencies, so every
reported percentile is an actual observed latency value.  Samples are sorted
into a canonical order before any computation, so results do not depend on
input ordering.  Malformed input raises :class:`RouteLatencyError`; error
messages name the offending field and index but never echo the raw value.

The module is pure: no I/O, no global state, standard library only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Union

__all__ = [
    "LatencySample",
    "LatencySummary",
    "WindowBreach",
    "RouteLatencyError",
    "parse_samples",
    "nearest_rank_percentile",
    "summarize_latency",
    "timeout_rate",
    "sliding_window_breaches",
]


class RouteLatencyError(ValueError):
    """Raised for malformed samples or invalid parameters."""


@dataclass(frozen=True, order=True)
class LatencySample:
    """One timestamped route request measurement."""

    timestamp_s: float
    latency_ms: float
    timed_out: bool = False


@dataclass(frozen=True)
class LatencySummary:
    """Aggregate latency statistics.

    Percentiles are ``None`` when there are no samples.  ``timeout_rate`` is
    the fraction of samples with ``timed_out`` set (``0.0`` when empty).
    """

    sample_count: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    timeout_count: int
    timeout_rate: float


@dataclass(frozen=True)
class WindowBreach:
    """Statistics for one sliding window ``[start_s, end_s)``.

    ``breached`` is true when the window has at least ``min_samples`` samples
    and either its latency percentile exceeds ``max_latency_ms`` or its timeout
    rate exceeds ``max_timeout_rate``.
    """

    start_s: float
    end_s: float
    sample_count: int
    latency_ms: float | None
    timeout_rate: float
    breached: bool


SampleLike = Union[LatencySample, Mapping[str, Any]]


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_non_negative(value: object, field: str, index: int) -> float:
    if not _is_real(value):
        raise RouteLatencyError(f"sample {index}: '{field}' must be a real number")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise RouteLatencyError(f"sample {index}: '{field}' must be finite")
    if number < 0:
        raise RouteLatencyError(f"sample {index}: '{field}' must be non-negative")
    return number


def _parse_one(item: object, index: int) -> LatencySample:
    if isinstance(item, LatencySample):
        item = {
            "timestamp_s": item.timestamp_s,
            "latency_ms": item.latency_ms,
            "timed_out": item.timed_out,
        }
    if not isinstance(item, Mapping):
        raise RouteLatencyError(f"sample {index}: must be a mapping or LatencySample")
    if "timestamp_s" not in item:
        raise RouteLatencyError(f"sample {index}: missing 'timestamp_s'")
    if "latency_ms" not in item:
        raise RouteLatencyError(f"sample {index}: missing 'latency_ms'")
    timed_out = item.get("timed_out", False)
    if not isinstance(timed_out, bool):
        raise RouteLatencyError(f"sample {index}: 'timed_out' must be a bool")
    return LatencySample(
        timestamp_s=_finite_non_negative(item["timestamp_s"], "timestamp_s", index),
        latency_ms=_finite_non_negative(item["latency_ms"], "latency_ms", index),
        timed_out=timed_out,
    )


def parse_samples(records: Iterable[SampleLike]) -> tuple[LatencySample, ...]:
    """Validate records and return them as samples in canonical order.

    Canonical order is ascending by ``(timestamp_s, latency_ms, timed_out)``.
    Raises :class:`RouteLatencyError` on the first malformed record.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise RouteLatencyError("records must be an iterable of samples")
    parsed = [_parse_one(item, i) for i, item in enumerate(records)]
    parsed.sort()
    return tuple(parsed)


def _validate_percentile(percentile: object) -> float:
    if not _is_real(percentile):
        raise RouteLatencyError("percentile must be a real number")
    value = float(percentile)  # type: ignore[arg-type]
    if not math.isfinite(value) or not 0 < value <= 100:
        raise RouteLatencyError("percentile must be in the range (0, 100]")
    return value


def nearest_rank_percentile(values: Sequence[float], percentile: float) -> float | None:
    """Return the nearest-rank percentile of ``values`` (``None`` if empty).

    The rank is ``ceil(percentile / 100 * n)``, computed exactly, so p50 of
    four values is the second smallest.
    """
    p = _validate_percentile(percentile)
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    # Exact rank = ceil(p * n / 100); Fraction(repr) avoids binary float error.
    rank = math.ceil(Fraction(repr(p)) * len(ordered) / 100)
    rank = min(max(rank, 1), len(ordered))
    return ordered[rank - 1]


def timeout_rate(samples: Sequence[LatencySample]) -> float:
    """Fraction of samples that timed out (``0.0`` for no samples)."""
    if not samples:
        return 0.0
    return sum(1 for s in samples if s.timed_out) / len(samples)


def summarize_latency(records: Iterable[SampleLike]) -> LatencySummary:
    """Compute p50/p95/p99 latency and timeout statistics for all records."""
    samples = parse_samples(records)
    latencies = [s.latency_ms for s in samples]
    timeouts = sum(1 for s in samples if s.timed_out)
    return LatencySummary(
        sample_count=len(samples),
        p50_ms=nearest_rank_percentile(latencies, 50),
        p95_ms=nearest_rank_percentile(latencies, 95),
        p99_ms=nearest_rank_percentile(latencies, 99),
        timeout_count=timeouts,
        timeout_rate=timeout_rate(samples),
    )


def sliding_window_breaches(
    records: Iterable[SampleLike],
    *,
    window_s: float,
    step_s: float,
    max_latency_ms: float,
    max_timeout_rate: float,
    percentile: float = 95.0,
    min_samples: int = 1,
) -> tuple[WindowBreach, ...]:
    """Evaluate fixed-width sliding windows over the sample timeline.

    Windows are ``[k * step_s, k * step_s + window_s)`` for ``k = 0, 1, ...``
    up to and including the last sample timestamp.  A window contains the
    samples whose timestamp falls inside it.  Empty windows are reported with
    ``latency_ms=None`` and are never breached.  Latency breaches are judged
    on the given ``percentile`` of the window's latencies.
    """
    samples = parse_samples(records)
    if not _is_real(window_s) or not math.isfinite(window_s) or window_s <= 0:
        raise RouteLatencyError("window_s must be a positive finite number")
    if not _is_real(step_s) or not math.isfinite(step_s) or step_s <= 0:
        raise RouteLatencyError("step_s must be a positive finite number")
    if not _is_real(max_latency_ms) or not math.isfinite(max_latency_ms) or max_latency_ms < 0:
        raise RouteLatencyError("max_latency_ms must be a non-negative finite number")
    if not _is_real(max_timeout_rate) or not math.isfinite(max_timeout_rate) or not 0 <= max_timeout_rate <= 1:
        raise RouteLatencyError("max_timeout_rate must be in the range [0, 1]")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise RouteLatencyError("min_samples must be a positive integer")
    p = _validate_percentile(percentile)
    if not samples:
        return ()

    last = samples[-1].timestamp_s
    breaches: list[WindowBreach] = []
    k = 0
    while True:
        start = k * step_s
        if start > last:
            break
        end = start + window_s
        inside = [s for s in samples if start <= s.timestamp_s < end]
        latency = nearest_rank_percentile([s.latency_ms for s in inside], p)
        rate = timeout_rate(inside)
        breached = len(inside) >= min_samples and (
            (latency is not None and latency > max_latency_ms) or rate > max_timeout_rate
        )
        breaches.append(
            WindowBreach(
                start_s=start,
                end_s=end,
                sample_count=len(inside),
                latency_ms=latency,
                timeout_rate=rate,
                breached=breached,
            )
        )
        k += 1
    return tuple(breaches)
