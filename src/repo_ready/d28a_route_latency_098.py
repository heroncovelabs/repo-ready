"""Exact latency percentiles, timeout rates and sliding-window breaches.

Input is a sequence of timestamped latency samples.  Each sample is either a
:class:`LatencySample` or a mapping with the keys::

    {"timestamp_s": 12.5, "latency_ms": 83.0, "timed_out": False}

``timestamp_s`` and ``latency_ms`` are finite, non-negative real numbers
(booleans are rejected).  ``timed_out`` is optional and defaults to ``False``.

Percentiles use the exact nearest-rank method: for a sorted list of ``n``
values the ``p``-th percentile is the value at 1-based rank ``ceil(p * n / 100)``.
Results are deterministic and independent of input order.  Empty input is
valid and yields ``None`` percentiles, a zero timeout rate and no breaches.

Sliding-window breach detection anchors a window of ``window_s`` seconds at
each distinct sample timestamp ``t`` and covers samples with
``t <= timestamp_s < t + window_s``.  A window is a breach when its p95 latency
is strictly greater than ``threshold_ms``.

No I/O, no global state and no third-party dependencies.  Error messages name
the offending field and position but never echo the raw input value.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LatencySample",
    "LatencyReport",
    "WindowBreach",
    "nearest_rank_percentile",
    "analyze_route_latency",
]

_ALLOWED_KEYS = frozenset({"timestamp_s", "latency_ms", "timed_out"})


@dataclass(frozen=True, order=True)
class LatencySample:
    """One timestamped latency observation."""

    timestamp_s: float
    latency_ms: float
    timed_out: bool = False


@dataclass(frozen=True)
class WindowBreach:
    """A sliding window whose p95 latency exceeded the threshold."""

    start_s: float
    end_s: float
    samples: int
    p95_ms: float


@dataclass(frozen=True)
class LatencyReport:
    """Result of :func:`analyze_route_latency`.

    ``p50_ms``/``p95_ms``/``p99_ms`` are ``None`` when there are no samples.
    ``breaches`` is ordered by ascending ``start_s``.
    """

    sample_count: int
    timeout_count: int
    timeout_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    breaches: tuple[WindowBreach, ...]


def _finite_number(value: object, field: str, index: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"sample {index}: {field} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"sample {index}: {field} must be finite")
    if result < 0:
        raise ValueError(f"sample {index}: {field} must be non-negative")
    return result


def _coerce_sample(raw: object, index: int) -> LatencySample:
    if isinstance(raw, LatencySample):
        timestamp = _finite_number(raw.timestamp_s, "timestamp_s", index)
        latency = _finite_number(raw.latency_ms, "latency_ms", index)
        if not isinstance(raw.timed_out, bool):
            raise TypeError(f"sample {index}: timed_out must be a bool")
        return LatencySample(timestamp, latency, raw.timed_out)
    if not isinstance(raw, Mapping):
        raise TypeError(f"sample {index} must be a LatencySample or a mapping")
    unknown = set(raw) - _ALLOWED_KEYS
    if unknown:
        names = ", ".join(sorted(str(key) for key in unknown))
        raise ValueError(f"sample {index} has unknown field(s): {names}")
    for field in ("timestamp_s", "latency_ms"):
        if field not in raw:
            raise ValueError(f"sample {index} is missing required field {field}")
    timestamp = _finite_number(raw["timestamp_s"], "timestamp_s", index)
    latency = _finite_number(raw["latency_ms"], "latency_ms", index)
    timed_out = raw.get("timed_out", False)
    if not isinstance(timed_out, bool):
        raise TypeError(f"sample {index}: timed_out must be a bool")
    return LatencySample(timestamp, latency, timed_out)


def nearest_rank_percentile(sorted_values: Sequence[float], percentile: float) -> float:
    """Return the nearest-rank ``percentile`` of an ascending ``sorted_values``.

    ``percentile`` must satisfy ``0 < percentile <= 100``.  The sequence must be
    non-empty and already sorted ascending; this is not re-checked for speed.
    """
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise TypeError("percentile must be a real number")
    if not math.isfinite(percentile) or not 0 < percentile <= 100:
        raise ValueError("percentile must be in the range (0, 100]")
    if len(sorted_values) == 0:
        raise ValueError("cannot compute a percentile of an empty sequence")
    n = len(sorted_values)
    # ceil(p * n / 100) computed in integers when p is integral for exactness.
    if float(percentile).is_integer():
        rank = -(-int(percentile) * n // 100)
    else:
        rank = math.ceil(percentile * n / 100)
    rank = min(max(rank, 1), n)
    return float(sorted_values[rank - 1])


def _breaches(
    samples: Sequence[LatencySample], window_s: float, threshold_ms: float
) -> tuple[WindowBreach, ...]:
    breaches: list[WindowBreach] = []
    seen_starts: set[float] = set()
    for anchor in samples:
        start = anchor.timestamp_s
        if start in seen_starts:
            continue
        seen_starts.add(start)
        end = start + window_s
        window = sorted(
            s.latency_ms for s in samples if start <= s.timestamp_s < end
        )
        p95 = nearest_rank_percentile(window, 95)
        if p95 > threshold_ms:
            breaches.append(WindowBreach(start, end, len(window), p95))
    return tuple(breaches)


def analyze_route_latency(
    samples: Sequence[object],
    *,
    window_s: float | None = None,
    threshold_ms: float | None = None,
) -> LatencyReport:
    """Compute latency percentiles, timeout rate and window breaches.

    ``window_s`` and ``threshold_ms`` must be given together to enable breach
    detection; ``window_s`` must be finite and > 0 and ``threshold_ms`` finite
    and >= 0.  Breach detection is skipped when both are ``None``.
    """
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise TypeError("samples must be a sequence of samples")
    if (window_s is None) != (threshold_ms is None):
        raise ValueError("window_s and threshold_ms must be provided together")
    if window_s is not None:
        if isinstance(window_s, bool) or not isinstance(window_s, (int, float)):
            raise TypeError("window_s must be a real number")
        if not math.isfinite(window_s) or window_s <= 0:
            raise ValueError("window_s must be a finite number greater than 0")
        window_s = float(window_s)
    if threshold_ms is not None:
        if isinstance(threshold_ms, bool) or not isinstance(threshold_ms, (int, float)):
            raise TypeError("threshold_ms must be a real number")
        if not math.isfinite(threshold_ms) or threshold_ms < 0:
            raise ValueError("threshold_ms must be a finite number >= 0")
        threshold_ms = float(threshold_ms)

    coerced = [_coerce_sample(raw, i) for i, raw in enumerate(samples)]
    # Canonical order makes every output independent of input ordering.
    ordered = sorted(coerced)
    n = len(ordered)
    if n == 0:
        return LatencyReport(0, 0, 0.0, None, None, None, ())

    latencies = sorted(s.latency_ms for s in ordered)
    timeouts = sum(1 for s in ordered if s.timed_out)
    breaches: tuple[WindowBreach, ...] = ()
    if window_s is not None and threshold_ms is not None:
        breaches = _breaches(ordered, window_s, threshold_ms)
    return LatencyReport(
        sample_count=n,
        timeout_count=timeouts,
        timeout_rate=timeouts / n,
        p50_ms=nearest_rank_percentile(latencies, 50),
        p95_ms=nearest_rank_percentile(latencies, 95),
        p99_ms=nearest_rank_percentile(latencies, 99),
        breaches=breaches,
    )
