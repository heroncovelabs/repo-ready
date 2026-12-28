"""Route latency percentiles, timeout rates and sliding-window breaches (d28a-038).

Each sample is a mapping with:

* ``timestamp_s`` - finite, non-negative number of seconds (event time);
* ``latency_ms`` - finite, non-negative number of milliseconds;
* ``timed_out`` - optional bool, defaults to ``False``.

``analyze_route_latency`` reports:

* exact nearest-rank p50/p95/p99 latency over all samples (``None`` when there
  are no samples);
* the timeout rate (timed-out samples / samples);
* one :class:`WindowIndicator` per distinct sample timestamp ``t``, computed
  over the samples with ``t - window_s < timestamp_s <= t``. A window is
  breached when its p95 latency exceeds ``threshold_ms`` or its timeout rate
  exceeds ``max_timeout_rate``.

The module is pure: it uses only the standard library, has no side effects and
its output does not depend on input ordering. Malformed input raises
:class:`RouteLatencyError`; error messages name the offending field and index
but never echo the input values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MAX_TIMEOUT_RATE",
    "DEFAULT_WINDOW_S",
    "LatencyReport",
    "LatencySample",
    "RouteLatencyError",
    "WindowIndicator",
    "analyze_route_latency",
    "nearest_rank_percentile",
    "normalize_samples",
]

DEFAULT_WINDOW_S = 60.0
DEFAULT_MAX_TIMEOUT_RATE = 0.05


class RouteLatencyError(ValueError):
    """Raised when samples or parameters fail validation."""


@dataclass(frozen=True)
class LatencySample:
    """One validated latency observation."""

    timestamp_s: float
    latency_ms: float
    timed_out: bool = False


@dataclass(frozen=True)
class WindowIndicator:
    """Latency and timeout statistics for the window ending at ``window_end_s``."""

    window_end_s: float
    sample_count: int
    p95_ms: float
    timeout_rate: float
    latency_breach: bool
    timeout_breach: bool

    @property
    def breached(self) -> bool:
        return self.latency_breach or self.timeout_breach


@dataclass(frozen=True)
class LatencyReport:
    """Result of :func:`analyze_route_latency`.

    ``windows`` is sorted by ``window_end_s``. Percentile fields are ``None``
    when there are no samples.
    """

    sample_count: int
    timeout_count: int
    timeout_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    windows: tuple[WindowIndicator, ...]

    @property
    def breach_count(self) -> int:
        return sum(1 for window in self.windows if window.breached)


def _fail(message: str) -> RouteLatencyError:
    return RouteLatencyError(message)


def _finite_number(value: Any, field: str, index: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(f"sample {index}: '{field}' must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise _fail(f"sample {index}: '{field}' must be finite")
    if number < 0:
        raise _fail(f"sample {index}: '{field}' must be non-negative")
    return number


def _positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(f"'{name}' must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise _fail(f"'{name}' must be a finite number greater than zero")
    return number


def _non_negative_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(f"'{name}' must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise _fail(f"'{name}' must be a finite number of at least zero")
    return number


def normalize_samples(samples: Sequence[Mapping[str, Any]]) -> tuple[LatencySample, ...]:
    """Validate raw records and return them sorted by (timestamp, latency, timed_out).

    Raises :class:`RouteLatencyError` for a non-sequence input, a non-mapping
    record, a missing or unknown key, a non-numeric / non-finite / negative
    value, or a non-bool ``timed_out``.
    """
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise _fail("samples must be a sequence of mappings")
    allowed = {"timestamp_s", "latency_ms", "timed_out"}
    required = {"timestamp_s", "latency_ms"}
    result: list[LatencySample] = []
    for index, record in enumerate(samples):
        if not isinstance(record, Mapping):
            raise _fail(f"sample {index}: must be a mapping")
        keys = set(record.keys())
        missing = sorted(required - keys)
        if missing:
            raise _fail(f"sample {index}: missing required key '{missing[0]}'")
        unknown = sorted(str(key) for key in keys - allowed)
        if unknown:
            raise _fail(f"sample {index}: unknown key '{unknown[0]}'")
        timestamp = _finite_number(record["timestamp_s"], "timestamp_s", index)
        latency = _finite_number(record["latency_ms"], "latency_ms", index)
        timed_out = record.get("timed_out", False)
        if not isinstance(timed_out, bool):
            raise _fail(f"sample {index}: 'timed_out' must be a bool")
        result.append(LatencySample(timestamp, latency, timed_out))
    result.sort(key=lambda s: (s.timestamp_s, s.latency_ms, s.timed_out))
    return tuple(result)


def nearest_rank_percentile(sorted_values: Sequence[float], percentile: int) -> float:
    """Exact nearest-rank percentile of already-sorted, non-empty ``sorted_values``.

    ``percentile`` is an integer in ``1..100``; the result is
    ``sorted_values[ceil(percentile * n / 100) - 1]``.
    """
    if isinstance(percentile, bool) or not isinstance(percentile, int):
        raise _fail("percentile must be an integer")
    if not 1 <= percentile <= 100:
        raise _fail("percentile must be between 1 and 100")
    if len(sorted_values) == 0:
        raise _fail("cannot compute a percentile of an empty sequence")
    n = len(sorted_values)
    rank = -(-percentile * n // 100)  # integer ceiling division, exact
    return float(sorted_values[rank - 1])


def _window_indicator(
    window_end: float,
    members: Sequence[LatencySample],
    threshold_ms: float,
    max_timeout_rate: float,
) -> WindowIndicator:
    latencies = sorted(s.latency_ms for s in members)
    timeouts = sum(1 for s in members if s.timed_out)
    timeout_rate = timeouts / len(members)
    p95 = nearest_rank_percentile(latencies, 95)
    return WindowIndicator(
        window_end_s=window_end,
        sample_count=len(members),
        p95_ms=p95,
        timeout_rate=timeout_rate,
        latency_breach=p95 > threshold_ms,
        timeout_breach=timeout_rate > max_timeout_rate,
    )


def analyze_route_latency(
    samples: Sequence[Mapping[str, Any]],
    *,
    threshold_ms: float,
    window_s: float = DEFAULT_WINDOW_S,
    max_timeout_rate: float = DEFAULT_MAX_TIMEOUT_RATE,
) -> LatencyReport:
    """Compute latency percentiles, timeout rate and sliding-window breaches.

    ``threshold_ms`` is the p95 latency limit per window (finite, >= 0).
    ``window_s`` is the window length in seconds (finite, > 0).
    ``max_timeout_rate`` is the allowed timeout fraction per window, in ``[0, 1]``.
    """
    threshold = _non_negative_finite(threshold_ms, "threshold_ms")
    window = _positive_finite(window_s, "window_s")
    if isinstance(max_timeout_rate, bool) or not isinstance(max_timeout_rate, (int, float)):
        raise _fail("'max_timeout_rate' must be a number")
    max_rate = float(max_timeout_rate)
    if not math.isfinite(max_rate) or not 0.0 <= max_rate <= 1.0:
        raise _fail("'max_timeout_rate' must be between 0 and 1")

    normalized = normalize_samples(samples)
    if not normalized:
        return LatencyReport(
            sample_count=0,
            timeout_count=0,
            timeout_rate=0.0,
            p50_ms=None,
            p95_ms=None,
            p99_ms=None,
            windows=(),
        )

    latencies = sorted(s.latency_ms for s in normalized)
    timeout_count = sum(1 for s in normalized if s.timed_out)
    windows: list[WindowIndicator] = []
    for end in sorted({s.timestamp_s for s in normalized}):
        members = [s for s in normalized if end - window < s.timestamp_s <= end]
        windows.append(_window_indicator(end, members, threshold, max_rate))

    return LatencyReport(
        sample_count=len(normalized),
        timeout_count=timeout_count,
        timeout_rate=timeout_count / len(normalized),
        p50_ms=nearest_rank_percentile(latencies, 50),
        p95_ms=nearest_rank_percentile(latencies, 95),
        p99_ms=nearest_rank_percentile(latencies, 99),
        windows=tuple(windows),
    )
