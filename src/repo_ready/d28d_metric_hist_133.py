"""Deterministic fixed-bucket latency histogram (variant d28d-133).

``build_histogram`` sorts non-negative latency samples into buckets defined by
strictly increasing upper bounds.  Bucket ``i`` holds samples ``v`` with
``bounds[i - 1] < v <= bounds[i]``; a final overflow bucket holds samples above
the last bound.  ``percentile`` linearly interpolates inside the bucket that
contains the requested rank, clamped to the observed minimum and maximum.
``merge_histograms`` combines histograms sharing the same bounds, and
``histogram_to_json`` / ``histogram_from_dict`` round-trip a canonical record.

All inputs are strictly validated (booleans, NaN and infinities are rejected),
and identical input always yields byte-identical JSON.  Only the standard
library is used.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

__all__ = [
    "Histogram",
    "build_histogram",
    "histogram_from_dict",
    "histogram_to_dict",
    "histogram_to_json",
    "merge_histograms",
    "percentile",
]

RECORD_KEYS = frozenset({"bounds", "counts", "count", "sum", "min", "max"})


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_value(value: object, what: str) -> float:
    if not _is_real(value):
        raise ValueError(f"{what} must be a real number, got {value!r}")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    if number < 0:
        raise ValueError(f"{what} must be non-negative, got {value!r}")
    return number


def _check_bounds(bounds: object) -> Tuple[float, ...]:
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, (list, tuple)):
        raise ValueError("bounds must be a list or tuple of numbers")
    if not bounds:
        raise ValueError("bounds must not be empty")
    checked = tuple(_check_value(bound, "bound") for bound in bounds)
    for previous, current in zip(checked, checked[1:]):
        if current <= previous:
            raise ValueError("bounds must be strictly increasing")
    return checked


@dataclass(frozen=True)
class Histogram:
    """Immutable fixed-bucket histogram; ``counts`` has one overflow slot."""

    bounds: Tuple[float, ...]
    counts: Tuple[int, ...]
    total: float = 0.0
    minimum: Optional[float] = None
    maximum: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bounds", _check_bounds(self.bounds))
        if not isinstance(self.counts, (list, tuple)):
            raise ValueError("counts must be a list or tuple of integers")
        if len(self.counts) != len(self.bounds) + 1:
            raise ValueError("counts must have exactly one more entry than bounds")
        for count in self.counts:
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise ValueError(f"counts must be non-negative integers, got {count!r}")
        object.__setattr__(self, "counts", tuple(self.counts))
        object.__setattr__(self, "total", _check_value(self.total, "sum"))
        if self.count == 0:
            if self.minimum is not None or self.maximum is not None or self.total != 0:
                raise ValueError("an empty histogram must have no min, max or sum")
            return
        if self.minimum is None or self.maximum is None:
            raise ValueError("a non-empty histogram needs min and max")
        minimum = _check_value(self.minimum, "min")
        maximum = _check_value(self.maximum, "max")
        if minimum > maximum:
            raise ValueError("min must not exceed max")
        if self.counts[self._bucket_of(minimum)] == 0:
            raise ValueError("min does not fall in a populated bucket")
        if self.counts[self._bucket_of(maximum)] == 0:
            raise ValueError("max does not fall in a populated bucket")
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    @property
    def count(self) -> int:
        return sum(self.counts)

    def _bucket_of(self, value: float) -> int:
        return bisect_left(self.bounds, value)


def build_histogram(samples: Iterable[float], bounds: Sequence[float]) -> Histogram:
    """Bucket ``samples`` by ``bounds``; an empty iterable gives an empty histogram."""
    if isinstance(samples, (str, bytes, Mapping)):
        raise ValueError("samples must be an iterable of numbers")
    checked_bounds = _check_bounds(bounds)
    values = [_check_value(sample, "sample") for sample in samples]
    counts = [0] * (len(checked_bounds) + 1)
    for value in values:
        counts[bisect_left(checked_bounds, value)] += 1
    if not values:
        return Histogram(checked_bounds, tuple(counts))
    return Histogram(
        checked_bounds,
        tuple(counts),
        total=math.fsum(values),
        minimum=min(values),
        maximum=max(values),
    )


def percentile(histogram: Histogram, q: float) -> Optional[float]:
    """Estimate the ``q``-th percentile (0-100); ``None`` for an empty histogram."""
    if not _is_real(q) or not 0 <= q <= 100:
        raise ValueError(f"q must be a number between 0 and 100, got {q!r}")
    if histogram.count == 0:
        return None
    assert histogram.minimum is not None and histogram.maximum is not None
    if q == 0:
        return histogram.minimum
    if q == 100:
        return histogram.maximum
    rank = q / 100 * histogram.count
    cumulative = 0
    for index, bucket_count in enumerate(histogram.counts):
        if bucket_count == 0 or cumulative + bucket_count < rank:
            cumulative += bucket_count
            continue
        lower = histogram.minimum
        if index > 0:
            lower = max(lower, histogram.bounds[index - 1])
        upper = histogram.maximum
        if index < len(histogram.bounds):
            upper = min(upper, histogram.bounds[index])
        return lower + (upper - lower) * (rank - cumulative) / bucket_count
    return histogram.maximum


def merge_histograms(first: Histogram, second: Histogram) -> Histogram:
    """Combine two histograms that share identical bounds."""
    if not isinstance(first, Histogram) or not isinstance(second, Histogram):
        raise ValueError("merge_histograms expects two Histogram instances")
    if first.bounds != second.bounds:
        raise ValueError("cannot merge histograms with different bounds")
    counts = tuple(a + b for a, b in zip(first.counts, second.counts))
    extremes = [h for h in (first, second) if h.count]
    if not extremes:
        return Histogram(first.bounds, counts)
    return Histogram(
        first.bounds,
        counts,
        total=math.fsum((first.total, second.total)),
        minimum=min(h.minimum for h in extremes),  # type: ignore[type-var]
        maximum=max(h.maximum for h in extremes),  # type: ignore[type-var]
    )


def histogram_to_dict(histogram: Histogram) -> dict:
    """Return the canonical JSON-ready record for ``histogram``."""
    return {
        "bounds": list(histogram.bounds),
        "counts": list(histogram.counts),
        "count": histogram.count,
        "sum": histogram.total,
        "min": histogram.minimum,
        "max": histogram.maximum,
    }


def histogram_to_json(histogram: Histogram) -> str:
    """Serialize ``histogram`` to compact JSON with sorted keys."""
    return json.dumps(
        histogram_to_dict(histogram), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def histogram_from_dict(record: Any) -> Histogram:
    """Rebuild a histogram from a record produced by ``histogram_to_dict``."""
    if not isinstance(record, Mapping):
        raise ValueError("record must be a mapping")
    keys = set(record)
    if keys != RECORD_KEYS:
        missing = sorted(RECORD_KEYS - keys)
        extra = sorted(str(key) for key in keys - RECORD_KEYS)
        raise ValueError(f"malformed record: missing {missing}, unexpected {extra}")
    histogram = Histogram(
        record["bounds"],
        record["counts"],
        total=record["sum"],
        minimum=record["min"],
        maximum=record["max"],
    )
    declared = record["count"]
    if not isinstance(declared, int) or isinstance(declared, bool) or declared != histogram.count:
        raise ValueError("record count does not match the bucket counts")
    return histogram
