"""Route latency statistics (variant d28a-138).

Computes exact nearest-rank p50/p95/p99 latency percentiles, timeout rates and
sliding-window breach indicators from timestamped samples. Stdlib only, pure
functions, no side effects.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "LatencySample",
    "LatencySummary",
    "RouteLatencyError",
    "WindowBreach",
    "parse_samples",
    "percentile",
    "sliding_window_breaches",
    "summarize_latency",
]


class RouteLatencyError(ValueError):
    """Raised when latency samples or parameters are invalid."""


def _require_finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RouteLatencyError(f"{label} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise RouteLatencyError(f"{label} must be finite, got {value!r}")
    return float(value)


def _require_positive(value: object, label: str) -> float:
    number = _require_finite(value, label)
    if number <= 0:
        raise RouteLatencyError(f"{label} must be > 0, got {value!r}")
    return number


@dataclass(frozen=True)
class LatencySample:
    """One request observation: when it started, how long it took, and whether it timed out."""

    timestamp: float
    latency_ms: float
    timed_out: bool = False

    def __post_init__(self) -> None:
        _require_finite(self.timestamp, "timestamp")
        latency = _require_finite(self.latency_ms, "latency_ms")
        if latency < 0:
            raise RouteLatencyError(f"latency_ms must be >= 0, got {self.latency_ms!r}")
        if not isinstance(self.timed_out, bool):
            raise RouteLatencyError(
                f"timed_out must be a bool, got {type(self.timed_out).__name__}"
            )


@dataclass(frozen=True)
class LatencySummary:
    """Aggregate statistics; percentiles are None when there are no samples."""

    count: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    timeout_count: int
    timeout_rate: float


@dataclass(frozen=True)
class WindowBreach:
    """Statistics for the half-open window [start, end) and whether it breached."""

    start: float
    end: float
    summary: LatencySummary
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
            raise RouteLatencyError(
                f"record {index} must be a mapping, got {type(record).__name__}"
            )
        missing = [key for key in ("timestamp", "latency_ms") if key not in record]
        if missing:
            raise RouteLatencyError(f"record {index} is missing {', '.join(missing)}")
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
    return tuple(samples)


def percentile(values: Iterable[float], q: float) -> float:
    """Return the exact nearest-rank ``q``-th percentile (0 < q <= 100) of ``values``.

    The result is always one of the observed values; no interpolation is done.
    """
    level = _require_finite(q, "q")
    if not 0 < level <= 100:
        raise RouteLatencyError(f"q must be in (0, 100], got {q!r}")
    ordered = sorted(_require_finite(value, "value") for value in values)
    if not ordered:
        raise RouteLatencyError("cannot compute a percentile of no values")
    rank = math.ceil(Fraction(level) * len(ordered) / 100)
    return ordered[rank - 1]


def _validated(samples: Iterable[LatencySample]) -> list[LatencySample]:
    items = list(samples)
    for index, sample in enumerate(items):
        if not isinstance(sample, LatencySample):
            raise RouteLatencyError(
                f"sample {index} must be a LatencySample, got {type(sample).__name__}"
            )
    return items


def _summarize(samples: list[LatencySample]) -> LatencySummary:
    if not samples:
        return LatencySummary(0, None, None, None, 0, 0.0)
    latencies = [sample.latency_ms for sample in samples]
    timeouts = sum(1 for sample in samples if sample.timed_out)
    return LatencySummary(
        count=len(samples),
        p50_ms=percentile(latencies, 50),
        p95_ms=percentile(latencies, 95),
        p99_ms=percentile(latencies, 99),
        timeout_count=timeouts,
        timeout_rate=timeouts / len(samples),
    )


def summarize_latency(samples: Iterable[LatencySample]) -> LatencySummary:
    """Summarize all samples; timed-out samples count toward percentiles too."""
    return _summarize(_validated(samples))


def sliding_window_breaches(
    samples: Iterable[LatencySample],
    window_s: float,
    step_s: float,
    *,
    p95_threshold_ms: float | None = None,
    timeout_rate_threshold: float | None = None,
) -> tuple[WindowBreach, ...]:
    """Evaluate fixed-size windows stepped from the earliest sample timestamp.

    Windows are half-open ``[start, start + window_s)`` and are emitted in
    ascending start order until a window starts after the latest sample. A
    window breaches when its p95 exceeds ``p95_threshold_ms`` or its timeout
    rate exceeds ``timeout_rate_threshold`` (strictly greater). Empty windows
    never breach.
    """
    window = _require_positive(window_s, "window_s")
    step = _require_positive(step_s, "step_s")
    if p95_threshold_ms is None and timeout_rate_threshold is None:
        raise RouteLatencyError(
            "at least one of p95_threshold_ms or timeout_rate_threshold is required"
        )
    if p95_threshold_ms is not None and _require_finite(p95_threshold_ms, "p95_threshold_ms") < 0:
        raise RouteLatencyError(f"p95_threshold_ms must be >= 0, got {p95_threshold_ms!r}")
    if timeout_rate_threshold is not None and not (
        0 <= _require_finite(timeout_rate_threshold, "timeout_rate_threshold") <= 1
    ):
        raise RouteLatencyError(
            f"timeout_rate_threshold must be in [0, 1], got {timeout_rate_threshold!r}"
        )

    ordered = sorted(_validated(samples), key=lambda sample: sample.timestamp)
    if not ordered:
        return ()

    origin = ordered[0].timestamp
    last = ordered[-1].timestamp
    results = []
    index = 0
    while (start := origin + index * step) <= last:
        end = start + window
        members = [sample for sample in ordered if start <= sample.timestamp < end]
        summary = _summarize(members)
        results.append(
            WindowBreach(
                start=start,
                end=end,
                summary=summary,
                latency_breached=(
                    p95_threshold_ms is not None
                    and summary.p95_ms is not None
                    and summary.p95_ms > p95_threshold_ms
                ),
                timeout_breached=(
                    timeout_rate_threshold is not None
                    and summary.count > 0
                    and summary.timeout_rate > timeout_rate_threshold
                ),
            )
        )
        index += 1
    return tuple(results)
