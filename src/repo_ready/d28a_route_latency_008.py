"""Route latency percentiles, timeout rates and sliding-window breaches (d28a-008).

Pure, stdlib-only helpers.  Input is a sequence of timestamped latency samples,
each either a :class:`LatencySample` or a mapping with the keys::

    {"timestamp_s": 12.5, "latency_ms": 180.0, "timed_out": False}

``timed_out`` is optional and defaults to ``False``.  Any other key, a
non-finite or negative number, a boolean used as a number, or a wrong type
raises :class:`RouteLatencyError`.  Error messages name the offending field and
index but never echo the offending value.

Percentiles use the exact nearest-rank method: for ``n`` sorted values the
``p``-th percentile is the value at 1-based rank ``ceil(p * n / 100)``, computed
with :class:`fractions.Fraction` so there is no floating-point rounding.  Timed
out samples count toward latency percentiles with the latency they recorded.

Sliding-window breach indicators evaluate the window
``(end - window_s, end]`` at the timestamp of every sample.  A window is
breached when its p95 latency is strictly greater than ``threshold_ms``.

All outputs are deterministic and independent of input order: samples are
sorted by ``(timestamp_s, latency_ms, timed_out)`` before use.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Union

__all__ = [
    "LatencySample",
    "RouteLatencyError",
    "RouteLatencySummary",
    "WindowBreach",
    "parse_sample",
    "parse_samples",
    "percentile",
    "summarize",
    "sliding_window_breaches",
]

_ALLOWED_KEYS = frozenset({"timestamp_s", "latency_ms", "timed_out"})

Number = Union[int, float]


class RouteLatencyError(ValueError):
    """Raised for invalid route latency input."""


@dataclass(frozen=True)
class LatencySample:
    """One timestamped latency observation."""

    timestamp_s: float
    latency_ms: float
    timed_out: bool = False


@dataclass(frozen=True)
class RouteLatencySummary:
    """Aggregate statistics over a set of samples.

    Percentile fields are ``None`` when there are no samples.
    """

    samples: int
    timeouts: int
    timeout_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


@dataclass(frozen=True)
class WindowBreach:
    """Breach indicator for the sliding window ending at ``window_end_s``."""

    window_end_s: float
    samples: int
    timeouts: int
    p95_ms: float
    breached: bool


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_number(value: Any, field: str, where: str) -> float:
    if not _is_real_number(value):
        raise RouteLatencyError(f"{where}: {field} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise RouteLatencyError(f"{where}: {field} must be a finite number")
    return result


def _non_negative(value: Any, field: str, where: str) -> float:
    result = _finite_number(value, field, where)
    if result < 0:
        raise RouteLatencyError(f"{where}: {field} must be non-negative")
    return result


def _where(index: int | None) -> str:
    return "sample" if index is None else f"sample at index {index}"


def parse_sample(record: LatencySample | Mapping[str, Any], index: int | None = None) -> LatencySample:
    """Validate one record and return it as a :class:`LatencySample`."""
    where = _where(index)
    if isinstance(record, LatencySample):
        timestamp = _finite_number(record.timestamp_s, "timestamp_s", where)
        latency = _non_negative(record.latency_ms, "latency_ms", where)
        timed_out = record.timed_out
        if not isinstance(timed_out, bool):
            raise RouteLatencyError(f"{where}: timed_out must be a bool")
        return LatencySample(timestamp, latency, timed_out)
    if not isinstance(record, Mapping):
        raise RouteLatencyError(f"{where}: must be a mapping or LatencySample")
    unknown = sorted(str(key) for key in record if key not in _ALLOWED_KEYS)
    if unknown:
        raise RouteLatencyError(f"{where}: unknown field(s): {', '.join(unknown)}")
    for field in ("timestamp_s", "latency_ms"):
        if field not in record:
            raise RouteLatencyError(f"{where}: missing required field {field}")
    timestamp = _finite_number(record["timestamp_s"], "timestamp_s", where)
    latency = _non_negative(record["latency_ms"], "latency_ms", where)
    timed_out = record.get("timed_out", False)
    if not isinstance(timed_out, bool):
        raise RouteLatencyError(f"{where}: timed_out must be a bool")
    return LatencySample(timestamp, latency, timed_out)


def parse_samples(records: Sequence[LatencySample | Mapping[str, Any]]) -> tuple[LatencySample, ...]:
    """Validate all records and return them sorted deterministically.

    Sort key is ``(timestamp_s, latency_ms, timed_out)``.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise RouteLatencyError("samples must be a sequence of records")
    parsed = [parse_sample(record, index) for index, record in enumerate(records)]
    return tuple(sorted(parsed, key=_sort_key))


def _sort_key(sample: LatencySample) -> tuple[float, float, bool]:
    return (sample.timestamp_s, sample.latency_ms, sample.timed_out)


def _check_percent(pct: Any) -> Fraction:
    if not _is_real_number(pct) or not math.isfinite(float(pct)):
        raise RouteLatencyError("percentile must be a finite number")
    value = Fraction(pct)
    if value <= 0 or value > 100:
        raise RouteLatencyError("percentile must be in the range (0, 100]")
    return value


def percentile(latencies_ms: Sequence[Number], pct: Number) -> float:
    """Exact nearest-rank percentile of non-negative finite latencies.

    Raises :class:`RouteLatencyError` for an empty input, a percentile outside
    ``(0, 100]``, or any invalid latency value.
    """
    value = _check_percent(pct)
    if isinstance(latencies_ms, (str, bytes)) or not isinstance(latencies_ms, Sequence):
        raise RouteLatencyError("latencies_ms must be a sequence of numbers")
    if len(latencies_ms) == 0:
        raise RouteLatencyError("cannot compute a percentile of an empty sequence")
    values = sorted(
        _non_negative(item, "latency", f"latency at index {i}")
        for i, item in enumerate(latencies_ms)
    )
    rank = math.ceil(value * len(values) / 100)
    return values[max(rank, 1) - 1]


def _nearest_rank(sorted_values: Sequence[float], pct: int) -> float:
    rank = math.ceil(Fraction(pct) * len(sorted_values) / 100)
    return sorted_values[max(rank, 1) - 1]


def summarize(records: Sequence[LatencySample | Mapping[str, Any]]) -> RouteLatencySummary:
    """Compute sample count, timeout rate and p50/p95/p99 latency.

    An empty input yields zero counts, a timeout rate of ``0.0`` and ``None``
    percentiles rather than an error.
    """
    samples = parse_samples(records)
    return _summarize_samples(samples)


def _summarize_samples(samples: Sequence[LatencySample]) -> RouteLatencySummary:
    count = len(samples)
    timeouts = sum(1 for s in samples if s.timed_out)
    if count == 0:
        return RouteLatencySummary(0, 0, 0.0, None, None, None)
    latencies = sorted(s.latency_ms for s in samples)
    return RouteLatencySummary(
        samples=count,
        timeouts=timeouts,
        timeout_rate=timeouts / count,
        p50_ms=_nearest_rank(latencies, 50),
        p95_ms=_nearest_rank(latencies, 95),
        p99_ms=_nearest_rank(latencies, 99),
    )


def sliding_window_breaches(
    records: Sequence[LatencySample | Mapping[str, Any]],
    window_s: Number,
    threshold_ms: Number,
) -> tuple[WindowBreach, ...]:
    """Evaluate breach indicators for the window ending at each sample.

    For every sample (in deterministic order) the window covers timestamps
    ``t`` with ``end - window_s < t <= end``.  Each returned
    :class:`WindowBreach` reports that window's sample count, timeouts and p95
    latency, and whether ``p95_ms > threshold_ms``.  Windows ending at the same
    timestamp are reported once per sample but share the same window contents.
    """
    window = _finite_number(window_s, "window_s", "window")
    if window <= 0:
        raise RouteLatencyError("window_s must be positive")
    threshold = _non_negative(threshold_ms, "threshold_ms", "threshold")
    samples = parse_samples(records)
    breaches: list[WindowBreach] = []
    for end_sample in samples:
        end = end_sample.timestamp_s
        in_window = [s for s in samples if end - window < s.timestamp_s <= end]
        latencies = sorted(s.latency_ms for s in in_window)
        p95 = _nearest_rank(latencies, 95)
        breaches.append(
            WindowBreach(
                window_end_s=end,
                samples=len(in_window),
                timeouts=sum(1 for s in in_window if s.timed_out),
                p95_ms=p95,
                breached=p95 > threshold,
            )
        )
    return tuple(breaches)
