"""Deterministic fixed-bucket latency histogram (variant d28d-013).

Buckets are defined by strictly increasing, finite, positive upper bounds.
A sample ``v`` lands in the first bucket whose upper bound satisfies
``v <= bound``; samples above the last bound land in a trailing overflow
bucket. Percentiles are estimated by linear interpolation inside the bucket
that holds the requested rank, clamped to the observed min/max.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "DEFAULT_FIELD",
    "Histogram",
    "build_histogram",
    "histogram_from_records",
    "merge_histograms",
    "percentile",
    "to_dict",
    "to_json",
]

DEFAULT_FIELD = "latency_ms"


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_sample(value: object, where: str) -> float:
    if not _is_number(value):
        raise TypeError(f"{where}: sample must be an int or float, got {type(value).__name__}")
    sample = float(value)  # type: ignore[arg-type]
    if not math.isfinite(sample):
        raise ValueError(f"{where}: sample must be finite, got {value!r}")
    if sample < 0:
        raise ValueError(f"{where}: sample must be non-negative, got {value!r}")
    return sample


def _validate_bounds(bounds: Sequence[float]) -> tuple[float, ...]:
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence):
        raise TypeError("bounds must be a sequence of numbers")
    if not bounds:
        raise ValueError("bounds must contain at least one upper bound")
    result: list[float] = []
    for index, bound in enumerate(bounds):
        if not _is_number(bound):
            raise TypeError(f"bounds[{index}] must be an int or float, got {type(bound).__name__}")
        value = float(bound)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"bounds[{index}] must be finite and positive, got {bound!r}")
        if result and value <= result[-1]:
            raise ValueError(f"bounds must be strictly increasing; bounds[{index}]={bound!r}")
        result.append(value)
    return tuple(result)


@dataclass(frozen=True)
class Histogram:
    """Immutable histogram snapshot.

    ``counts`` has ``len(bounds) + 1`` entries; the last one is the overflow
    bucket. ``minimum`` and ``maximum`` are ``None`` exactly when empty.
    """

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    total: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bounds", _validate_bounds(self.bounds))
        counts = tuple(self.counts)
        if len(counts) != len(self.bounds) + 1:
            raise ValueError(
                f"counts must have {len(self.bounds) + 1} entries, got {len(counts)}"
            )
        for index, count in enumerate(counts):
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise ValueError(f"counts[{index}] must be a non-negative int, got {count!r}")
        object.__setattr__(self, "counts", counts)
        if not _is_number(self.total) or not math.isfinite(self.total) or self.total < 0:
            raise ValueError(f"total must be a finite non-negative number, got {self.total!r}")
        if self.count == 0:
            if self.minimum is not None or self.maximum is not None or self.total != 0:
                raise ValueError("empty histogram must have total 0 and no minimum/maximum")
            return
        if self.minimum is None or self.maximum is None:
            raise ValueError("non-empty histogram requires minimum and maximum")
        low = _validate_sample(self.minimum, "minimum")
        high = _validate_sample(self.maximum, "maximum")
        if low > high:
            raise ValueError("minimum must not exceed maximum")
        if _bucket_index(self.bounds, low) != _first_nonempty(counts):
            raise ValueError("minimum does not fall in the first non-empty bucket")
        if _bucket_index(self.bounds, high) != _last_nonempty(counts):
            raise ValueError("maximum does not fall in the last non-empty bucket")

    @property
    def count(self) -> int:
        return sum(self.counts)

    @property
    def mean(self) -> float | None:
        return self.total / self.count if self.count else None


def _bucket_index(bounds: tuple[float, ...], value: float) -> int:
    return bisect_left(bounds, value)


def _first_nonempty(counts: tuple[int, ...]) -> int:
    return next(i for i, c in enumerate(counts) if c)


def _last_nonempty(counts: tuple[int, ...]) -> int:
    return max(i for i, c in enumerate(counts) if c)


def build_histogram(samples: Iterable[float], bounds: Sequence[float]) -> Histogram:
    """Bucket ``samples`` into a histogram with the given upper ``bounds``."""
    checked_bounds = _validate_bounds(bounds)
    if isinstance(samples, (str, bytes, Mapping)):
        raise TypeError("samples must be an iterable of numbers")
    counts = [0] * (len(checked_bounds) + 1)
    total = 0.0
    minimum: float | None = None
    maximum: float | None = None
    for index, raw in enumerate(samples):
        sample = _validate_sample(raw, f"samples[{index}]")
        counts[_bucket_index(checked_bounds, sample)] += 1
        total += sample
        minimum = sample if minimum is None else min(minimum, sample)
        maximum = sample if maximum is None else max(maximum, sample)
    return Histogram(checked_bounds, tuple(counts), total, minimum, maximum)


def histogram_from_records(
    records: Iterable[Mapping[str, Any]],
    bounds: Sequence[float],
    field: str = DEFAULT_FIELD,
) -> Histogram:
    """Build a histogram from mapping records holding a latency ``field``.

    Malformed records (non-mappings, missing field, invalid value) raise
    ``ValueError`` naming the offending record index.
    """
    samples: list[float] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"records[{index}] must be a mapping, got {type(record).__name__}")
        if field not in record:
            raise ValueError(f"records[{index}] is missing field {field!r}")
        try:
            samples.append(_validate_sample(record[field], f"records[{index}].{field}"))
        except TypeError as exc:
            raise ValueError(str(exc)) from exc
    return build_histogram(samples, bounds)


def merge_histograms(first: Histogram, second: Histogram) -> Histogram:
    """Combine two histograms that share identical bounds."""
    if first.bounds != second.bounds:
        raise ValueError("cannot merge histograms with different bounds")
    counts = tuple(a + b for a, b in zip(first.counts, second.counts))
    lows = [v for v in (first.minimum, second.minimum) if v is not None]
    highs = [v for v in (first.maximum, second.maximum) if v is not None]
    return Histogram(
        first.bounds,
        counts,
        first.total + second.total,
        min(lows) if lows else None,
        max(highs) if highs else None,
    )


def percentile(histogram: Histogram, q: float) -> float | None:
    """Estimate the ``q``-th percentile (0-100); ``None`` for an empty histogram."""
    if not _is_number(q) or not math.isfinite(q) or not 0 <= q <= 100:
        raise ValueError(f"q must be a number in [0, 100], got {q!r}")
    if histogram.count == 0:
        return None
    assert histogram.minimum is not None and histogram.maximum is not None
    if q == 0:
        return histogram.minimum
    rank = q / 100 * histogram.count
    cumulative = 0
    for index, count in enumerate(histogram.counts):
        if count == 0:
            continue
        if cumulative + count >= rank:
            lower = histogram.bounds[index - 1] if index > 0 else 0.0
            upper = histogram.bounds[index] if index < len(histogram.bounds) else histogram.maximum
            lower = max(lower, histogram.minimum)
            upper = min(upper, histogram.maximum)
            fraction = (rank - cumulative) / count
            return lower + (upper - lower) * fraction
        cumulative += count
    return histogram.maximum  # pragma: no cover - rank never exceeds count


def to_dict(histogram: Histogram) -> dict[str, Any]:
    """Return a JSON-ready dict with buckets in ascending bound order."""
    buckets = [
        {"le": bound, "count": count}
        for bound, count in zip(histogram.bounds, histogram.counts)
    ]
    buckets.append({"le": "+Inf", "count": histogram.counts[-1]})
    return {
        "buckets": buckets,
        "count": histogram.count,
        "max": histogram.maximum,
        "min": histogram.minimum,
        "sum": histogram.total,
    }


def to_json(histogram: Histogram) -> str:
    """Serialise ``histogram`` to compact, key-sorted JSON."""
    return json.dumps(to_dict(histogram), sort_keys=True, separators=(",", ":"))
