"""Route latency statistics (variant d28a-048).

Computes exact nearest-rank p50/p95/p99 latency percentiles, timeout rates and
sliding-window breach indicators from timestamped samples. Stdlib only, pure
functions, no side effects.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "LatencySample",
    "LatencySummary",
    "RouteLatencyError",
    "WindowIndicator",
    "parse_samples",
    "percentile",
    "sliding_window_breaches",
    "summarize",
]

_REQUIRED_KEYS = ("timestamp", "latency_ms")


class RouteLatencyError(ValueError):
    """Raised when samples or parameters are invalid."""


@dataclass(frozen=True, order=True)
class LatencySample:
    """One observed request: when it happened, how long it took, whether it timed out."""

    timestamp: float
    latency_ms: float
    timed_out: bool = False

    def __post_init__(self) -> None:
        _check_number(self.timestamp, "timestamp")
        _check_number(self.latency_ms, "latency_ms")
        if self.latency_ms < 0:
            raise RouteLatencyError(f"latency_ms must be >= 0, got {self.latency_ms!r}")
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
class WindowIndicator:
    """Percentile of the samples in ``(window_end - window_s, window_end]``."""

    window_start: float
    window_end: float
    count: int
    value_ms: float
    breached: bool


def _check_number(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RouteLatencyError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise RouteLatencyError(f"{name} must be finite, got {value!r}")


def parse_samples(records: Iterable[Mapping[str, object]]) -> tuple[LatencySample, ...]:
    """Validate raw mapping records and return samples sorted by timestamp.

    Each record needs ``timestamp`` and ``latency_ms``; ``timed_out`` is optional
    and defaults to ``False``. Unknown keys are rejected.
    """
    samples = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise RouteLatencyError(f"record {index}: expected a mapping, got {type(record).__name__}")
        missing = [key for key in _REQUIRED_KEYS if key not in record]
        if missing:
            raise RouteLatencyError(f"record {index}: missing key(s) {', '.join(missing)}")
        unknown = sorted(str(key) for key in record if key not in (*_REQUIRED_KEYS, "timed_out"))
        if unknown:
            raise RouteLatencyError(f"record {index}: unknown key(s) {', '.join(unknown)}")
        try:
            samples.append(
                LatencySample(
                    timestamp=record["timestamp"],  # type: ignore[arg-type]
                    latency_ms=record["latency_ms"],  # type: ignore[arg-type]
                    timed_out=record.get("timed_out", False),  # type: ignore[arg-type]
                )
            )
        except RouteLatencyError as exc:
            raise RouteLatencyError(f"record {index}: {exc}") from None
    return tuple(sorted(samples))


def percentile(values: Sequence[float], q: float) -> float:
    """Return the exact nearest-rank ``q``-th percentile (0 < q <= 100) of ``values``.

    The result is always one of the observed values.
    """
    _check_number(q, "q")
    if not 0 < q <= 100:
        raise RouteLatencyError(f"q must be in (0, 100], got {q!r}")
    if not values:
        raise RouteLatencyError("cannot compute a percentile of no values")
    ordered = sorted(values)
    rank = math.ceil(Fraction(q) * len(ordered) / 100)
    return ordered[rank - 1]


def summarize(samples: Iterable[LatencySample]) -> LatencySummary:
    """Compute count, timeout rate and p50/p95/p99 over all samples."""
    items = list(samples)
    for index, sample in enumerate(items):
        if not isinstance(sample, LatencySample):
            raise RouteLatencyError(f"sample {index}: expected LatencySample, got {type(sample).__name__}")
    if not items:
        return LatencySummary(count=0, timeout_count=0, timeout_rate=0.0, p50=None, p95=None, p99=None)
    latencies = [sample.latency_ms for sample in items]
    timeout_count = sum(sample.timed_out for sample in items)
    return LatencySummary(
        count=len(items),
        timeout_count=timeout_count,
        timeout_rate=timeout_count / len(items),
        p50=percentile(latencies, 50),
        p95=percentile(latencies, 95),
        p99=percentile(latencies, 99),
    )


def sliding_window_breaches(
    samples: Iterable[LatencySample],
    window_s: float,
    threshold_ms: float,
    q: float = 95,
) -> tuple[WindowIndicator, ...]:
    """Evaluate a trailing window ending at each distinct sample timestamp.

    A window ending at ``t`` holds the samples with ``t - window_s < timestamp <= t``.
    It is breached when its ``q``-th percentile is strictly above ``threshold_ms``.
    Indicators are returned in ascending ``window_end`` order.
    """
    _check_number(window_s, "window_s")
    if window_s <= 0:
        raise RouteLatencyError(f"window_s must be > 0, got {window_s!r}")
    _check_number(threshold_ms, "threshold_ms")
    if threshold_ms < 0:
        raise RouteLatencyError(f"threshold_ms must be >= 0, got {threshold_ms!r}")
    _check_number(q, "q")
    if not 0 < q <= 100:
        raise RouteLatencyError(f"q must be in (0, 100], got {q!r}")

    items = list(samples)
    for index, sample in enumerate(items):
        if not isinstance(sample, LatencySample):
            raise RouteLatencyError(f"sample {index}: expected LatencySample, got {type(sample).__name__}")
    items.sort()

    indicators = []
    start = 0
    for end, sample in enumerate(items):
        if end + 1 < len(items) and items[end + 1].timestamp == sample.timestamp:
            continue
        window_end = sample.timestamp
        window_start = window_end - window_s
        while items[start].timestamp <= window_start:
            start += 1
        value = percentile([s.latency_ms for s in items[start : end + 1]], q)
        indicators.append(
            WindowIndicator(
                window_start=window_start,
                window_end=window_end,
                count=end + 1 - start,
                value_ms=value,
                breached=value > threshold_ms,
            )
        )
    return tuple(indicators)
