"""Route latency statistics (variant d28a-058).

Computes exact p50/p95/p99 latency percentiles, timeout rates and
sliding-window breach indicators from timestamped samples. Percentiles use the
nearest-rank method, so every reported value is an observed latency. All
functions are pure: inputs are never mutated and results are deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LatencyError",
    "LatencySample",
    "LatencySummary",
    "WindowBreach",
    "parse_samples",
    "percentile",
    "summarize",
    "sliding_window_breaches",
]


class LatencyError(ValueError):
    """Raised when latency samples or parameters are invalid."""


def _require_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LatencyError(f"{label} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise LatencyError(f"{label} must be finite, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class LatencySample:
    """One observed request: when it started, how long it took, and whether it timed out."""

    timestamp: float
    latency_ms: float
    timed_out: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _require_number(self.timestamp, "timestamp"))
        latency = _require_number(self.latency_ms, "latency_ms")
        if latency < 0:
            raise LatencyError(f"latency_ms must be >= 0, got {latency!r}")
        object.__setattr__(self, "latency_ms", latency)
        if not isinstance(self.timed_out, bool):
            raise LatencyError(f"timed_out must be a bool, got {type(self.timed_out).__name__}")


@dataclass(frozen=True)
class LatencySummary:
    """Aggregate statistics; percentiles are ``None`` when there are no samples."""

    count: int
    p50: float | None
    p95: float | None
    p99: float | None
    timeout_count: int
    timeout_rate: float


@dataclass(frozen=True)
class WindowBreach:
    """Breach indicator for the window ``(end - window_s, end]`` ending at a sample."""

    start: float
    end: float
    count: int
    p95: float
    timeout_rate: float
    latency_breached: bool
    timeout_breached: bool

    @property
    def breached(self) -> bool:
        return self.latency_breached or self.timeout_breached


_REQUIRED_FIELDS = ("timestamp", "latency_ms")


def parse_samples(records: Iterable[Mapping[str, Any]]) -> tuple[LatencySample, ...]:
    """Validate raw records and return samples sorted by timestamp (stable for ties)."""
    samples: list[LatencySample] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise LatencyError(f"record {index} must be a mapping, got {type(record).__name__}")
        for field in _REQUIRED_FIELDS:
            if field not in record:
                raise LatencyError(f"record {index} is missing required field {field!r}")
        try:
            samples.append(
                LatencySample(
                    timestamp=record["timestamp"],
                    latency_ms=record["latency_ms"],
                    timed_out=record.get("timed_out", False),
                )
            )
        except LatencyError as exc:
            raise LatencyError(f"record {index}: {exc}") from None
    return tuple(sorted(samples, key=lambda sample: sample.timestamp))


def percentile(values: Sequence[float], q: float) -> float:
    """Return the exact nearest-rank ``q``-th percentile (0 < q <= 100) of ``values``."""
    q = _require_number(q, "q")
    if not 0 < q <= 100:
        raise LatencyError(f"q must be in (0, 100], got {q!r}")
    if not values:
        raise LatencyError("cannot compute a percentile of no values")
    ordered = sorted(values)
    rank = math.ceil(q / 100 * len(ordered))
    return ordered[rank - 1]


def _check_samples(samples: Sequence[LatencySample]) -> None:
    for index, sample in enumerate(samples):
        if not isinstance(sample, LatencySample):
            raise LatencyError(
                f"sample {index} must be a LatencySample, got {type(sample).__name__}"
            )


def summarize(samples: Sequence[LatencySample]) -> LatencySummary:
    """Compute p50/p95/p99 latency and the timeout rate over all samples."""
    _check_samples(samples)
    if not samples:
        return LatencySummary(0, None, None, None, 0, 0.0)
    latencies = [sample.latency_ms for sample in samples]
    timeouts = sum(sample.timed_out for sample in samples)
    return LatencySummary(
        count=len(samples),
        p50=percentile(latencies, 50),
        p95=percentile(latencies, 95),
        p99=percentile(latencies, 99),
        timeout_count=timeouts,
        timeout_rate=timeouts / len(samples),
    )


def sliding_window_breaches(
    samples: Sequence[LatencySample],
    window_s: float,
    p95_threshold_ms: float,
    max_timeout_rate: float = 1.0,
) -> tuple[WindowBreach, ...]:
    """Evaluate one trailing window per sample, ordered by window end.

    A window breaches on latency when its p95 is strictly above
    ``p95_threshold_ms`` and on timeouts when its timeout rate is strictly above
    ``max_timeout_rate``. Samples sharing a timestamp share one window.
    """
    _check_samples(samples)
    window_s = _require_number(window_s, "window_s")
    if window_s <= 0:
        raise LatencyError(f"window_s must be > 0, got {window_s!r}")
    threshold = _require_number(p95_threshold_ms, "p95_threshold_ms")
    if threshold < 0:
        raise LatencyError(f"p95_threshold_ms must be >= 0, got {threshold!r}")
    max_rate = _require_number(max_timeout_rate, "max_timeout_rate")
    if not 0 <= max_rate <= 1:
        raise LatencyError(f"max_timeout_rate must be in [0, 1], got {max_rate!r}")

    ordered = sorted(samples, key=lambda sample: sample.timestamp)
    breaches: list[WindowBreach] = []
    left = 0
    for right, sample in enumerate(ordered):
        if right + 1 < len(ordered) and ordered[right + 1].timestamp == sample.timestamp:
            continue
        start = sample.timestamp - window_s
        while ordered[left].timestamp <= start:
            left += 1
        window = ordered[left : right + 1]
        p95 = percentile([s.latency_ms for s in window], 95)
        rate = sum(s.timed_out for s in window) / len(window)
        breaches.append(
            WindowBreach(
                start=start,
                end=sample.timestamp,
                count=len(window),
                p95=p95,
                timeout_rate=rate,
                latency_breached=p95 > threshold,
                timeout_breached=rate > max_rate,
            )
        )
    return tuple(breaches)
