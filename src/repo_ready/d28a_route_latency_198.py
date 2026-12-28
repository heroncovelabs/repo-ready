"""Route latency statistics from timestamped samples (variant d28a-198).

``parse_samples`` validates raw mapping records into ``LatencySample`` values.
``summarize_latency`` reports the sample count, timeout rate and exact
p50/p95/p99 latencies.  ``sliding_window_breaches`` evaluates a trailing time
window ending at every distinct sample timestamp and flags windows whose
percentile latency or timeout rate exceeds the given limits.

Percentiles use the nearest-rank method, so every reported value is an
observed latency and no interpolation is involved.  Samples are processed in
``(timestamp, latency_ms, timed_out)`` order, so results never depend on input
order.  Invalid input raises ``LatencyInputError`` with a message naming the
offending record and field.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

PERCENTILES = (50, 95, 99)


class LatencyInputError(ValueError):
    """Raised when samples, records or parameters are malformed."""


@dataclass(frozen=True, order=True)
class LatencySample:
    """One request observation: when it happened, how long it took, and whether it timed out."""

    timestamp: float
    latency_ms: float
    timed_out: bool = False

    def __post_init__(self) -> None:
        _require_number(self.timestamp, "timestamp")
        _require_number(self.latency_ms, "latency_ms")
        if self.latency_ms < 0:
            raise LatencyInputError(f"latency_ms must be >= 0, got {self.latency_ms!r}")
        if not isinstance(self.timed_out, bool):
            raise LatencyInputError(
                f"timed_out must be a bool, got {type(self.timed_out).__name__}"
            )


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
    """Statistics for the window ``(window_start, window_end]`` and whether it breached."""

    window_start: float
    window_end: float
    count: int
    percentile_ms: float
    timeout_rate: float
    latency_breached: bool
    timeout_breached: bool

    @property
    def breached(self) -> bool:
        return self.latency_breached or self.timeout_breached


def _require_number(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LatencyInputError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise LatencyInputError(f"{name} must be finite, got {value!r}")


def _require_positive(value: object, name: str) -> None:
    _require_number(value, name)
    if value <= 0:  # type: ignore[operator]
        raise LatencyInputError(f"{name} must be > 0, got {value!r}")


def _require_samples(samples: Iterable[LatencySample]) -> list[LatencySample]:
    if isinstance(samples, (str, bytes, Mapping)):
        raise LatencyInputError("samples must be an iterable of LatencySample")
    checked = list(samples)
    for index, sample in enumerate(checked):
        if not isinstance(sample, LatencySample):
            raise LatencyInputError(
                f"samples[{index}] must be a LatencySample, got {type(sample).__name__}"
            )
    return sorted(checked)


def parse_samples(records: Iterable[Mapping[str, object]]) -> tuple[LatencySample, ...]:
    """Validate raw records with ``timestamp``, ``latency_ms`` and optional ``timed_out`` keys.

    Returns samples sorted by ``(timestamp, latency_ms, timed_out)``.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise LatencyInputError("records must be an iterable of mappings")
    samples = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise LatencyInputError(
                f"record {index} must be a mapping, got {type(record).__name__}"
            )
        for key in ("timestamp", "latency_ms"):
            if key not in record:
                raise LatencyInputError(f"record {index} is missing required field {key!r}")
        try:
            samples.append(
                LatencySample(
                    timestamp=record["timestamp"],  # type: ignore[arg-type]
                    latency_ms=record["latency_ms"],  # type: ignore[arg-type]
                    timed_out=record.get("timed_out", False),  # type: ignore[arg-type]
                )
            )
        except LatencyInputError as exc:
            raise LatencyInputError(f"record {index}: {exc}") from None
    return tuple(sorted(samples))


def percentile(values: Sequence[float], q: float) -> float:
    """Return the nearest-rank ``q``-th percentile (0 < q <= 100) of non-empty ``values``."""
    _require_number(q, "q")
    if not 0 < q <= 100:
        raise LatencyInputError(f"q must be in (0, 100], got {q!r}")
    if not values:
        raise LatencyInputError("percentile of an empty sequence is undefined")
    ordered = sorted(values)
    rank = math.ceil(q / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def summarize_latency(samples: Iterable[LatencySample]) -> LatencySummary:
    """Compute count, timeout rate and p50/p95/p99 over all samples."""
    ordered = _require_samples(samples)
    if not ordered:
        return LatencySummary(0, 0, 0.0, None, None, None)
    latencies = [sample.latency_ms for sample in ordered]
    timeouts = sum(sample.timed_out for sample in ordered)
    p50, p95, p99 = (percentile(latencies, q) for q in PERCENTILES)
    return LatencySummary(
        count=len(ordered),
        timeout_count=timeouts,
        timeout_rate=timeouts / len(ordered),
        p50=p50,
        p95=p95,
        p99=p99,
    )


def sliding_window_breaches(
    samples: Iterable[LatencySample],
    window_s: float,
    threshold_ms: float,
    *,
    q: float = 95,
    max_timeout_rate: float = 1.0,
    min_samples: int = 1,
) -> tuple[WindowBreach, ...]:
    """Evaluate the trailing window ``(t - window_s, t]`` at each distinct sample timestamp ``t``.

    A window breaches on latency when its ``q``-th percentile exceeds
    ``threshold_ms`` and on timeouts when its timeout rate exceeds
    ``max_timeout_rate``.  Windows holding fewer than ``min_samples`` samples
    are skipped.  Results are ordered by ``window_end``.
    """
    _require_positive(window_s, "window_s")
    _require_number(threshold_ms, "threshold_ms")
    if threshold_ms < 0:
        raise LatencyInputError(f"threshold_ms must be >= 0, got {threshold_ms!r}")
    _require_number(q, "q")
    if not 0 < q <= 100:
        raise LatencyInputError(f"q must be in (0, 100], got {q!r}")
    _require_number(max_timeout_rate, "max_timeout_rate")
    if not 0 <= max_timeout_rate <= 1:
        raise LatencyInputError(
            f"max_timeout_rate must be in [0, 1], got {max_timeout_rate!r}"
        )
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise LatencyInputError(f"min_samples must be an int >= 1, got {min_samples!r}")

    ordered = _require_samples(samples)
    results = []
    start = 0
    for end, sample in enumerate(ordered):
        if end + 1 < len(ordered) and ordered[end + 1].timestamp == sample.timestamp:
            continue
        window_end = sample.timestamp
        window_start = window_end - window_s
        while ordered[start].timestamp <= window_start:
            start += 1
        window = ordered[start : end + 1]
        if len(window) < min_samples:
            continue
        value = percentile([item.latency_ms for item in window], q)
        rate = sum(item.timed_out for item in window) / len(window)
        results.append(
            WindowBreach(
                window_start=window_start,
                window_end=window_end,
                count=len(window),
                percentile_ms=value,
                timeout_rate=rate,
                latency_breached=value > threshold_ms,
                timeout_breached=rate > max_timeout_rate,
            )
        )
    return tuple(results)
