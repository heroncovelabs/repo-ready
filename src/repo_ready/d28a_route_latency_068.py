"""Exact route latency percentiles, timeout rates and sliding-window breaches.

Each raw record is a mapping with a ``timestamp`` (finite number of seconds),
a ``latency_ms`` (finite, non-negative number) and an optional ``timed_out``
boolean (default ``False``)::

    {"timestamp": 12.5, "latency_ms": 180.0, "timed_out": False}

Percentiles use the nearest-rank method, so every reported value is an actual
observed latency.  Samples are always processed in ``(timestamp, latency_ms,
timed_out)`` order, making all results independent of input ordering.
Malformed records raise :class:`RouteLatencyError` naming the record index and
field; input values are never echoed into error messages.  The module is pure:
no I/O, no global state and no dependencies outside the standard library.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_WINDOW_PERCENTILE = 95.0


class RouteLatencyError(ValueError):
    """Raised when samples or parameters are invalid."""


@dataclass(frozen=True, order=True)
class LatencySample:
    """One timestamped latency observation for a route."""

    timestamp: float
    latency_ms: float
    timed_out: bool = False

    def __post_init__(self) -> None:
        _require_finite(self.timestamp, "timestamp")
        _require_finite(self.latency_ms, "latency_ms")
        if self.latency_ms < 0:
            raise RouteLatencyError("latency_ms must be non-negative")
        if not isinstance(self.timed_out, bool):
            raise RouteLatencyError("timed_out must be a bool")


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
class WindowResult:
    """Statistics for the trailing window ``[end - window_s, end]``."""

    start: float
    end: float
    count: int
    percentile_ms: float
    timeout_rate: float
    latency_breach: bool
    timeout_breach: bool

    @property
    def breached(self) -> bool:
        """Whether either the latency or the timeout threshold was exceeded."""
        return self.latency_breach or self.timeout_breach


def _require_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RouteLatencyError(f"{name} must be a number")
    if not math.isfinite(value):
        raise RouteLatencyError(f"{name} must be finite")
    return float(value)


def _require_quantile(q: Any) -> float:
    q = _require_finite(q, "q")
    if not 0 < q <= 100:
        raise RouteLatencyError("q must be in the range (0, 100]")
    return q


def parse_samples(records: Iterable[Mapping[str, Any]]) -> tuple[LatencySample, ...]:
    """Validate raw ``records`` and return samples in deterministic order."""
    if isinstance(records, (str, bytes, Mapping)):
        raise RouteLatencyError("records must be an iterable of mappings")
    samples = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise RouteLatencyError(f"record {index}: must be a mapping")
        for key in ("timestamp", "latency_ms"):
            if key not in record:
                raise RouteLatencyError(f"record {index}: missing field {key!r}")
        try:
            sample = LatencySample(
                timestamp=_require_finite(record["timestamp"], "timestamp"),
                latency_ms=_require_finite(record["latency_ms"], "latency_ms"),
                timed_out=record.get("timed_out", False),
            )
        except RouteLatencyError as exc:
            raise RouteLatencyError(f"record {index}: {exc}") from None
        samples.append(sample)
    return tuple(sorted(samples))


def percentile(values: Sequence[float], q: float) -> float:
    """Return the exact nearest-rank ``q``-th percentile (``0 < q <= 100``)."""
    q = _require_quantile(q)
    if not values:
        raise RouteLatencyError("values must not be empty")
    ordered = sorted(_require_finite(value, "value") for value in values)
    rank = math.ceil(q / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def summarize_latency(samples: Sequence[LatencySample]) -> LatencySummary:
    """Compute p50/p95/p99 latency and the timeout rate over ``samples``."""
    _require_samples(samples)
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


def sliding_window_breaches(
    samples: Sequence[LatencySample],
    *,
    window_s: float,
    threshold_ms: float,
    q: float = DEFAULT_WINDOW_PERCENTILE,
    max_timeout_rate: float | None = None,
) -> tuple[WindowResult, ...]:
    """Evaluate a trailing window ending at each distinct sample timestamp.

    A window ending at ``t`` holds every sample with
    ``t - window_s <= timestamp <= t``.  ``latency_breach`` is set when the
    window's ``q``-th percentile exceeds ``threshold_ms``; ``timeout_breach``
    is set when ``max_timeout_rate`` is given and the window's timeout rate
    exceeds it.  Results are ordered by window end.
    """
    _require_samples(samples)
    window_s = _require_finite(window_s, "window_s")
    if window_s <= 0:
        raise RouteLatencyError("window_s must be positive")
    threshold_ms = _require_finite(threshold_ms, "threshold_ms")
    if threshold_ms < 0:
        raise RouteLatencyError("threshold_ms must be non-negative")
    q = _require_quantile(q)
    if max_timeout_rate is not None:
        max_timeout_rate = _require_finite(max_timeout_rate, "max_timeout_rate")
        if not 0 <= max_timeout_rate <= 1:
            raise RouteLatencyError("max_timeout_rate must be in the range [0, 1]")

    ordered = sorted(samples)
    results = []
    first = 0
    for last, sample in enumerate(ordered):
        end = sample.timestamp
        if last + 1 < len(ordered) and ordered[last + 1].timestamp == end:
            continue
        start = end - window_s
        while ordered[first].timestamp < start:
            first += 1
        window = ordered[first : last + 1]
        timeout_rate = sum(1 for item in window if item.timed_out) / len(window)
        value = percentile([item.latency_ms for item in window], q)
        results.append(
            WindowResult(
                start=start,
                end=end,
                count=len(window),
                percentile_ms=value,
                timeout_rate=timeout_rate,
                latency_breach=value > threshold_ms,
                timeout_breach=max_timeout_rate is not None
                and timeout_rate > max_timeout_rate,
            )
        )
    return tuple(results)


def _require_samples(samples: Sequence[LatencySample]) -> None:
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise RouteLatencyError("samples must be a sequence of LatencySample")
    for index, sample in enumerate(samples):
        if not isinstance(sample, LatencySample):
            raise RouteLatencyError(f"sample {index}: must be a LatencySample")
