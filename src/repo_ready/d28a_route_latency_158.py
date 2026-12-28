"""Route latency percentiles, timeout rates and sliding-window breaches (variant d28a-158).

Percentiles use the nearest-rank method, so every reported value is an
observed latency rather than an interpolation. All functions are pure: inputs
are validated and never mutated, and results are ordered deterministically.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "LatencyError",
    "LatencySample",
    "LatencySummary",
    "WindowResult",
    "parse_samples",
    "percentile",
    "sliding_window_breaches",
    "summarize",
]

_RECORD_KEYS = frozenset({"timestamp", "latency_ms", "timed_out"})


class LatencyError(ValueError):
    """Raised when samples, records or parameters are invalid."""


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LatencyError(f"{label} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise LatencyError(f"{label} must be finite")
    return float(value)


@dataclass(frozen=True)
class LatencySample:
    """One request observation: when it happened, how long it took, and whether it timed out."""

    timestamp: float
    latency_ms: float
    timed_out: bool = False

    def __post_init__(self) -> None:
        _finite_number(self.timestamp, "timestamp")
        if _finite_number(self.latency_ms, "latency_ms") < 0:
            raise LatencyError("latency_ms must be >= 0")
        if not isinstance(self.timed_out, bool):
            raise LatencyError("timed_out must be a bool")


@dataclass(frozen=True)
class LatencySummary:
    """Aggregate statistics; percentiles are None when there are no samples."""

    count: int
    timeout_count: int
    timeout_rate: float
    p50: float | None
    p95: float | None
    p99: float | None


@dataclass(frozen=True)
class WindowResult:
    """Statistics for the window ``(end - window_s, end]`` ending at a sample timestamp."""

    start: float
    end: float
    count: int
    latency_ms: float
    timeout_rate: float
    latency_breached: bool
    timeout_breached: bool

    @property
    def breached(self) -> bool:
        return self.latency_breached or self.timeout_breached


def parse_samples(records: Iterable[Mapping[str, object]]) -> tuple[LatencySample, ...]:
    """Build samples from mappings with ``timestamp``, ``latency_ms`` and optional ``timed_out``."""
    samples = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise LatencyError(f"record {index} must be a mapping")
        unknown = sorted(set(record) - _RECORD_KEYS, key=str)
        if unknown:
            raise LatencyError(f"record {index} has unknown keys: {', '.join(map(str, unknown))}")
        for key in ("timestamp", "latency_ms"):
            if key not in record:
                raise LatencyError(f"record {index} is missing {key!r}")
        try:
            samples.append(
                LatencySample(
                    record["timestamp"],  # type: ignore[arg-type]
                    record["latency_ms"],  # type: ignore[arg-type]
                    record.get("timed_out", False),  # type: ignore[arg-type]
                )
            )
        except LatencyError as exc:
            raise LatencyError(f"record {index}: {exc}") from None
    return tuple(samples)


def _check_samples(samples: Iterable[LatencySample]) -> tuple[LatencySample, ...]:
    checked = tuple(samples)
    for index, sample in enumerate(checked):
        if not isinstance(sample, LatencySample):
            raise LatencyError(f"sample {index} must be a LatencySample")
    return checked


def _check_quantile(q: float) -> float:
    q = _finite_number(q, "percentile")
    if not 0 < q <= 100:
        raise LatencyError("percentile must be in (0, 100]")
    return q


def _nearest_rank(ordered: list[float], q: float) -> float:
    rank = max(1, math.ceil(q * len(ordered) / 100))
    return ordered[rank - 1]


def percentile(values: Iterable[float], q: float) -> float:
    """Return the nearest-rank ``q``-th percentile of ``values`` (``0 < q <= 100``)."""
    q = _check_quantile(q)
    ordered = sorted(_finite_number(value, "value") for value in values)
    if not ordered:
        raise LatencyError("cannot compute a percentile of no values")
    return _nearest_rank(ordered, q)


def summarize(samples: Iterable[LatencySample]) -> LatencySummary:
    """Compute count, timeout rate and p50/p95/p99 over all samples."""
    checked = _check_samples(samples)
    if not checked:
        return LatencySummary(0, 0, 0.0, None, None, None)
    ordered = sorted(sample.latency_ms for sample in checked)
    timeouts = sum(sample.timed_out for sample in checked)
    return LatencySummary(
        count=len(checked),
        timeout_count=timeouts,
        timeout_rate=timeouts / len(checked),
        p50=_nearest_rank(ordered, 50),
        p95=_nearest_rank(ordered, 95),
        p99=_nearest_rank(ordered, 99),
    )


def sliding_window_breaches(
    samples: Iterable[LatencySample],
    window_s: float,
    latency_threshold_ms: float,
    max_timeout_rate: float = 1.0,
    quantile: float = 95,
) -> tuple[WindowResult, ...]:
    """Evaluate one window per distinct sample timestamp, ordered by window end.

    A window breaches on latency when its ``quantile`` latency exceeds
    ``latency_threshold_ms`` and on timeouts when its timeout rate exceeds
    ``max_timeout_rate``. Input order does not affect the result.
    """
    checked = _check_samples(samples)
    if _finite_number(window_s, "window_s") <= 0:
        raise LatencyError("window_s must be > 0")
    if _finite_number(latency_threshold_ms, "latency_threshold_ms") < 0:
        raise LatencyError("latency_threshold_ms must be >= 0")
    if not 0 <= _finite_number(max_timeout_rate, "max_timeout_rate") <= 1:
        raise LatencyError("max_timeout_rate must be in [0, 1]")
    quantile = _check_quantile(quantile)

    ordered = sorted(checked, key=lambda s: (s.timestamp, s.latency_ms, s.timed_out))
    results = []
    left = 0
    for right, sample in enumerate(ordered):
        is_last_at_time = right + 1 == len(ordered) or ordered[right + 1].timestamp != sample.timestamp
        if not is_last_at_time:
            continue
        end = sample.timestamp
        start = end - window_s
        while ordered[left].timestamp <= start:
            left += 1
        window = ordered[left : right + 1]
        value = _nearest_rank(sorted(s.latency_ms for s in window), quantile)
        rate = sum(s.timed_out for s in window) / len(window)
        results.append(
            WindowResult(
                start=start,
                end=end,
                count=len(window),
                latency_ms=value,
                timeout_rate=rate,
                latency_breached=value > latency_threshold_ms,
                timeout_breached=rate > max_timeout_rate,
            )
        )
    return tuple(results)
