"""Exact route latency percentiles, timeout rates and sliding-window breaches.

Each sample is a mapping with a finite, non-negative ``latency_ms`` and a finite
``timestamp`` (seconds).  An optional ``timed_out`` boolean (default ``False``)
marks requests that hit a timeout::

    {"timestamp": 12.5, "latency_ms": 180.0, "timed_out": False}

Percentiles use the exact nearest-rank method: the p-th percentile of ``n``
sorted values is the value at 1-based rank ``ceil(p * n / 100)`` (rank 1 for
p == 0).  The percentile is read as its shortest decimal form (so ``0.1`` means
 one tenth), and the rank is computed with exact rational arithmetic, so no
interpolation or floating-point rounding affects the choice of rank.

``sliding_window_breaches`` anchors one window at every sample timestamp.  A
window covers the samples whose timestamp lies in ``[end - window_s, end]``
and is flagged as breached when its p95 latency exceeds ``threshold_ms``.

Malformed input raises ``RouteLatencyError`` with a message that names the
offending field and index but never echoes the raw value.  Results do not
depend on input order.  The module is pure: no I/O, no globals, no
third-party imports.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "RouteLatencyError",
    "RouteSample",
    "LatencyReport",
    "WindowBreach",
    "nearest_rank_percentile",
    "parse_samples",
    "summarize_latency",
    "sliding_window_breaches",
]


class RouteLatencyError(ValueError):
    """Raised when samples or parameters fail validation."""


@dataclass(frozen=True)
class RouteSample:
    """One validated latency observation."""

    timestamp: float
    latency_ms: float
    timed_out: bool = False


@dataclass(frozen=True)
class LatencyReport:
    """Summary statistics over a set of samples.

    Percentiles are ``None`` when there are no samples; ``timeout_rate`` is
    ``0.0`` in that case.  ``timeout_rate`` is a fraction in ``[0, 1]``.
    """

    count: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    timeout_count: int
    timeout_rate: float


@dataclass(frozen=True)
class WindowBreach:
    """Latency state of one sliding window ending at ``window_end``."""

    window_start: float
    window_end: float
    sample_count: int
    p95_ms: float
    breached: bool


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_number(value: Any, label: str) -> float:
    if not _is_real(value):
        raise RouteLatencyError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise RouteLatencyError(f"{label} must be a finite number")
    return result


def _positive_number(value: Any, label: str) -> float:
    result = _finite_number(value, label)
    if result <= 0:
        raise RouteLatencyError(f"{label} must be greater than zero")
    return result


def _validate_percentile(p: Any) -> float:
    result = _finite_number(p, "percentile")
    if not 0 <= result <= 100:
        raise RouteLatencyError("percentile must be between 0 and 100 inclusive")
    return result


def nearest_rank_percentile(values: Sequence[float], p: float) -> float:
    """Return the exact nearest-rank percentile ``p`` of ``values``.

    ``values`` may be given in any order.  Raises ``RouteLatencyError`` when
    ``values`` is empty or ``p`` is outside ``[0, 100]``.
    """
    pct = _validate_percentile(p)
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise RouteLatencyError("values must be a sequence of numbers")
    if len(values) == 0:
        raise RouteLatencyError("cannot compute a percentile of no values")
    ordered = sorted(_finite_number(v, "value") for v in values)
    rank = math.ceil(Fraction(repr(pct)) * len(ordered) / 100)
    index = min(max(rank, 1), len(ordered)) - 1
    return ordered[index]


def parse_samples(records: Sequence[Mapping[str, Any]]) -> tuple[RouteSample, ...]:
    """Validate raw records and return them sorted by (timestamp, latency, timeout).

    Each record needs ``timestamp`` and ``latency_ms`` (finite numbers; latency
    must be >= 0).  ``timed_out`` is optional and must be a bool when present.
    Unknown keys are ignored.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise RouteLatencyError("records must be a sequence of mappings")
    samples: list[RouteSample] = []
    for index, record in enumerate(records):
        where = f"record {index}"
        if not isinstance(record, Mapping):
            raise RouteLatencyError(f"{where} must be a mapping")
        for key in ("timestamp", "latency_ms"):
            if key not in record:
                raise RouteLatencyError(f"{where} is missing required field '{key}'")
        timestamp = _finite_number(record["timestamp"], f"{where} field 'timestamp'")
        latency = _finite_number(record["latency_ms"], f"{where} field 'latency_ms'")
        if latency < 0:
            raise RouteLatencyError(f"{where} field 'latency_ms' must be non-negative")
        timed_out = record.get("timed_out", False)
        if not isinstance(timed_out, bool):
            raise RouteLatencyError(f"{where} field 'timed_out' must be a bool")
        samples.append(RouteSample(timestamp, latency, timed_out))
    samples.sort(key=lambda s: (s.timestamp, s.latency_ms, s.timed_out))
    return tuple(samples)


def summarize_latency(records: Sequence[Mapping[str, Any]]) -> LatencyReport:
    """Compute p50/p95/p99 latency and timeout statistics for ``records``.

    An empty sequence yields a report with ``count`` 0, ``None`` percentiles
    and a ``timeout_rate`` of 0.0.
    """
    samples = parse_samples(records)
    if not samples:
        return LatencyReport(0, None, None, None, 0, 0.0)
    latencies = [s.latency_ms for s in samples]
    timeouts = sum(1 for s in samples if s.timed_out)
    return LatencyReport(
        count=len(samples),
        p50_ms=nearest_rank_percentile(latencies, 50),
        p95_ms=nearest_rank_percentile(latencies, 95),
        p99_ms=nearest_rank_percentile(latencies, 99),
        timeout_count=timeouts,
        timeout_rate=timeouts / len(samples),
    )


def sliding_window_breaches(
    records: Sequence[Mapping[str, Any]],
    window_s: float,
    threshold_ms: float,
) -> tuple[WindowBreach, ...]:
    """Flag each sliding window whose p95 latency exceeds ``threshold_ms``.

    One window is produced per distinct sample timestamp, in ascending order.
    The window ending at ``t`` covers samples with ``t - window_s <= timestamp <= t``
    and always contains at least the sample(s) at ``t``.  ``window_s`` must be
    finite and > 0; ``threshold_ms`` must be finite and >= 0.  An empty input
    yields an empty tuple.
    """
    window = _positive_number(window_s, "window_s")
    threshold = _finite_number(threshold_ms, "threshold_ms")
    if threshold < 0:
        raise RouteLatencyError("threshold_ms must be non-negative")
    samples = parse_samples(records)
    if not samples:
        return ()
    ends = sorted({s.timestamp for s in samples})
    breaches: list[WindowBreach] = []
    for end in ends:
        start = end - window
        in_window = [s.latency_ms for s in samples if start <= s.timestamp <= end]
        p95 = nearest_rank_percentile(in_window, 95)
        breaches.append(
            WindowBreach(
                window_start=start,
                window_end=end,
                sample_count=len(in_window),
                p95_ms=p95,
                breached=p95 > threshold,
            )
        )
    return tuple(breaches)
