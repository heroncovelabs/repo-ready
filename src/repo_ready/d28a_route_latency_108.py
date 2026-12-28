"""Route latency statistics from timestamped samples (variant d28a-108).

Computes exact nearest-rank p50/p95/p99 percentiles, timeout rates and
sliding-window breach indicators. Pure functions only: no I/O, no globals
mutated, stdlib only.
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
    "parse_sample",
    "percentile",
    "sliding_window_breaches",
    "summarize",
]


class RouteLatencyError(ValueError):
    """Raised when latency samples or parameters are invalid."""


def _require_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RouteLatencyError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise RouteLatencyError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True, order=True)
class LatencySample:
    """One request observation: when it happened, how long it took, and whether it timed out."""

    timestamp: float
    latency_ms: float
    timed_out: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _require_number(self.timestamp, "timestamp"))
        latency = _require_number(self.latency_ms, "latency_ms")
        if latency < 0:
            raise RouteLatencyError(f"latency_ms must be >= 0, got {self.latency_ms!r}")
        object.__setattr__(self, "latency_ms", latency)
        if not isinstance(self.timed_out, bool):
            raise RouteLatencyError(f"timed_out must be a bool, got {type(self.timed_out).__name__}")


@dataclass(frozen=True)
class LatencySummary:
    """Aggregate statistics; percentiles are ``None`` when there are no samples."""

    count: int
    timeout_count: int
    timeout_rate: float
    p50: float | None
    p95: float | None
    p99: float | None


@dataclass(frozen=True)
class WindowBreach:
    """Statistics for the window ``(end - window_s, end]`` ending at one sample."""

    start: float
    end: float
    count: int
    latency_ms: float
    timeout_rate: float
    breached: bool


_REQUIRED_FIELDS = ("timestamp", "latency_ms")
_KNOWN_FIELDS = frozenset(_REQUIRED_FIELDS + ("timed_out",))


def parse_sample(record: Mapping[str, object]) -> LatencySample:
    """Build a :class:`LatencySample` from a mapping, rejecting malformed records."""
    if not isinstance(record, Mapping):
        raise RouteLatencyError(f"record must be a mapping, got {type(record).__name__}")
    missing = [field for field in _REQUIRED_FIELDS if field not in record]
    if missing:
        raise RouteLatencyError(f"record is missing field(s): {', '.join(missing)}")
    unknown = sorted(str(key) for key in record if key not in _KNOWN_FIELDS)
    if unknown:
        raise RouteLatencyError(f"record has unknown field(s): {', '.join(unknown)}")
    return LatencySample(
        timestamp=record["timestamp"],  # type: ignore[arg-type]
        latency_ms=record["latency_ms"],  # type: ignore[arg-type]
        timed_out=record.get("timed_out", False),  # type: ignore[arg-type]
    )


def _validate_samples(samples: Iterable[LatencySample]) -> list[LatencySample]:
    if isinstance(samples, (str, bytes, Mapping)):
        raise RouteLatencyError("samples must be an iterable of LatencySample")
    items = list(samples)
    for index, sample in enumerate(items):
        if not isinstance(sample, LatencySample):
            raise RouteLatencyError(f"samples[{index}] must be a LatencySample, got {type(sample).__name__}")
    return sorted(items)


def _validate_quantile(q: object) -> float:
    value = _require_number(q, "q")
    if not 0 < value <= 100:
        raise RouteLatencyError(f"q must be in (0, 100], got {q!r}")
    return value


def _nearest_rank(sorted_values: Sequence[float], q: float) -> float:
    rank = math.ceil(q / 100 * len(sorted_values))
    return sorted_values[max(rank, 1) - 1]


def percentile(values: Iterable[float], q: float) -> float:
    """Return the exact nearest-rank ``q``-th percentile of ``values``.

    The result is always one of the input values. Raises on empty input.
    """
    quantile = _validate_quantile(q)
    if isinstance(values, (str, bytes)):
        raise RouteLatencyError("values must be an iterable of numbers")
    numbers = sorted(_require_number(value, f"values[{index}]") for index, value in enumerate(values))
    if not numbers:
        raise RouteLatencyError("cannot compute a percentile of no values")
    return _nearest_rank(numbers, quantile)


def summarize(samples: Iterable[LatencySample]) -> LatencySummary:
    """Return count, timeout rate and p50/p95/p99 for ``samples``."""
    items = _validate_samples(samples)
    if not items:
        return LatencySummary(count=0, timeout_count=0, timeout_rate=0.0, p50=None, p95=None, p99=None)
    latencies = sorted(sample.latency_ms for sample in items)
    timeouts = sum(sample.timed_out for sample in items)
    return LatencySummary(
        count=len(items),
        timeout_count=timeouts,
        timeout_rate=timeouts / len(items),
        p50=_nearest_rank(latencies, 50),
        p95=_nearest_rank(latencies, 95),
        p99=_nearest_rank(latencies, 99),
    )


def sliding_window_breaches(
    samples: Iterable[LatencySample],
    *,
    window_s: float,
    threshold_ms: float,
    q: float = 95,
    max_timeout_rate: float | None = None,
    min_samples: int = 1,
) -> tuple[WindowBreach, ...]:
    """Evaluate a trailing window ending at each distinct sample timestamp.

    A window is breached when it holds at least ``min_samples`` samples and
    either its ``q``-th percentile latency exceeds ``threshold_ms`` or its
    timeout rate exceeds ``max_timeout_rate`` (when given). Results are in
    ascending timestamp order.
    """
    window = _require_number(window_s, "window_s")
    if window <= 0:
        raise RouteLatencyError(f"window_s must be > 0, got {window_s!r}")
    threshold = _require_number(threshold_ms, "threshold_ms")
    if threshold < 0:
        raise RouteLatencyError(f"threshold_ms must be >= 0, got {threshold_ms!r}")
    quantile = _validate_quantile(q)
    rate_limit: float | None = None
    if max_timeout_rate is not None:
        rate_limit = _require_number(max_timeout_rate, "max_timeout_rate")
        if not 0 <= rate_limit <= 1:
            raise RouteLatencyError(f"max_timeout_rate must be in [0, 1], got {max_timeout_rate!r}")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise RouteLatencyError(f"min_samples must be a positive int, got {min_samples!r}")

    items = _validate_samples(samples)
    results: list[WindowBreach] = []
    start = 0
    for end, sample in enumerate(items):
        if end + 1 < len(items) and items[end + 1].timestamp == sample.timestamp:
            continue
        while items[start].timestamp <= sample.timestamp - window:
            start += 1
        in_window = items[start : end + 1]
        latency = _nearest_rank(sorted(s.latency_ms for s in in_window), quantile)
        timeout_rate = sum(s.timed_out for s in in_window) / len(in_window)
        breached = len(in_window) >= min_samples and (
            latency > threshold or (rate_limit is not None and timeout_rate > rate_limit)
        )
        results.append(
            WindowBreach(
                start=sample.timestamp - window,
                end=sample.timestamp,
                count=len(in_window),
                latency_ms=latency,
                timeout_rate=timeout_rate,
                breached=breached,
            )
        )
    return tuple(results)
