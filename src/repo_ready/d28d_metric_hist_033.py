"""Deterministic fixed-bucket latency histogram (metric_hist, variant d28d-033).

A :class:`LatencyHistogram` holds strictly increasing, finite, non-negative
bucket upper bounds plus one count per bucket and a trailing overflow bucket.
A value ``v`` lands in the first bucket whose bound satisfies ``v <= bound``;
values above the last bound land in the overflow bucket.

``build_histogram`` counts latencies, ``merge_histograms`` combines histograms
with identical bounds, ``percentile`` estimates a percentile by linear
interpolation inside the bucket holding the requested rank, and
``histogram_to_json`` / ``histogram_from_dict`` give a byte-stable JSON round
trip with strict validation of malformed records.  Only the standard library
is used.
"""

from __future__ import annotations

import bisect
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "LatencyHistogram",
    "build_histogram",
    "histogram_from_dict",
    "histogram_to_dict",
    "histogram_to_json",
    "merge_histograms",
    "percentile",
    "validate_bounds",
]

_RECORD_KEYS = frozenset({"bounds", "count", "counts", "max", "min", "sum"})


def _require_number(value: object, what: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return number


def _require_latency(value: object, what: str = "latency") -> float:
    number = _require_number(value, what)
    if number < 0:
        raise ValueError(f"{what} must be non-negative, got {value!r}")
    return number


def validate_bounds(bounds: Sequence[float]) -> tuple[float, ...]:
    """Return ``bounds`` as a tuple of floats after strict validation.

    Bounds must be a non-empty sequence of finite, non-negative numbers in
    strictly increasing order.
    """
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence):
        raise TypeError("bounds must be a sequence of numbers")
    if not bounds:
        raise ValueError("bounds must not be empty")
    result = tuple(_require_latency(bound, f"bounds[{index}]") for index, bound in enumerate(bounds))
    for index in range(1, len(result)):
        if result[index] <= result[index - 1]:
            raise ValueError("bounds must be strictly increasing")
    return result


@dataclass(frozen=True)
class LatencyHistogram:
    """Immutable fixed-bucket histogram.

    ``counts`` has ``len(bounds) + 1`` entries; the last one is the overflow
    bucket.  ``minimum`` and ``maximum`` are ``None`` exactly when the
    histogram is empty.
    """

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    total: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.bounds, tuple):
            raise TypeError("bounds must be a tuple")
        validate_bounds(self.bounds)
        if not isinstance(self.counts, tuple) or len(self.counts) != len(self.bounds) + 1:
            raise ValueError("counts must be a tuple with len(bounds) + 1 entries")
        for index, count in enumerate(self.counts):
            if isinstance(count, bool) or not isinstance(count, int):
                raise TypeError(f"counts[{index}] must be an int")
            if count < 0:
                raise ValueError(f"counts[{index}] must be non-negative")
        _require_latency(self.total, "total")
        if self.count == 0:
            if self.minimum is not None or self.maximum is not None or self.total != 0:
                raise ValueError("an empty histogram must have no min/max and a zero total")
            return
        if self.minimum is None or self.maximum is None:
            raise ValueError("a non-empty histogram must have min and max")
        minimum = _require_latency(self.minimum, "minimum")
        maximum = _require_latency(self.maximum, "maximum")
        if minimum > maximum:
            raise ValueError("minimum must not exceed maximum")
        if self.counts[_bucket_index(self.bounds, minimum)] == 0:
            raise ValueError("minimum does not fall in a populated bucket")
        if self.counts[_bucket_index(self.bounds, maximum)] == 0:
            raise ValueError("maximum does not fall in a populated bucket")

    @property
    def count(self) -> int:
        """Total number of recorded values."""
        return sum(self.counts)

    @classmethod
    def empty(cls, bounds: Sequence[float]) -> LatencyHistogram:
        """Return an empty histogram with the given bucket bounds."""
        valid = validate_bounds(bounds)
        return cls(bounds=valid, counts=(0,) * (len(valid) + 1))


def _bucket_index(bounds: tuple[float, ...], value: float) -> int:
    return bisect.bisect_left(bounds, value)


def build_histogram(values: Iterable[float], bounds: Sequence[float]) -> LatencyHistogram:
    """Count ``values`` into buckets defined by ``bounds``.

    Every value must be a finite, non-negative number; an empty iterable
    yields an empty histogram.
    """
    valid_bounds = validate_bounds(bounds)
    if isinstance(values, (str, bytes)):
        raise TypeError("values must be an iterable of numbers")
    counts = [0] * (len(valid_bounds) + 1)
    latencies = [_require_latency(value, f"values[{index}]") for index, value in enumerate(values)]
    for latency in latencies:
        counts[_bucket_index(valid_bounds, latency)] += 1
    if not latencies:
        return LatencyHistogram.empty(valid_bounds)
    return LatencyHistogram(
        bounds=valid_bounds,
        counts=tuple(counts),
        total=math.fsum(latencies),
        minimum=min(latencies),
        maximum=max(latencies),
    )


def merge_histograms(first: LatencyHistogram, second: LatencyHistogram) -> LatencyHistogram:
    """Return a histogram holding the values of both inputs.

    Both histograms must share identical bounds.
    """
    if not isinstance(first, LatencyHistogram) or not isinstance(second, LatencyHistogram):
        raise TypeError("merge_histograms expects LatencyHistogram instances")
    if first.bounds != second.bounds:
        raise ValueError("cannot merge histograms with different bounds")
    if second.count == 0:
        return first
    if first.count == 0:
        return second
    assert first.minimum is not None and first.maximum is not None
    assert second.minimum is not None and second.maximum is not None
    return LatencyHistogram(
        bounds=first.bounds,
        counts=tuple(a + b for a, b in zip(first.counts, second.counts)),
        total=first.total + second.total,
        minimum=min(first.minimum, second.minimum),
        maximum=max(first.maximum, second.maximum),
    )


def percentile(histogram: LatencyHistogram, q: float) -> float | None:
    """Estimate the ``q``-th percentile (``0 <= q <= 100``) of ``histogram``.

    The target rank ``q / 100 * count`` is located in its bucket and the
    result is interpolated linearly between the bucket edges, which are
    clamped to the observed minimum and maximum.  Returns ``None`` for an
    empty histogram.
    """
    if not isinstance(histogram, LatencyHistogram):
        raise TypeError("percentile expects a LatencyHistogram")
    quantile = _require_number(q, "q")
    if not 0 <= quantile <= 100:
        raise ValueError(f"q must be between 0 and 100, got {q!r}")
    if histogram.count == 0:
        return None
    assert histogram.minimum is not None and histogram.maximum is not None
    if quantile == 0:
        return histogram.minimum
    rank = quantile / 100 * histogram.count
    cumulative = 0
    for index, bucket_count in enumerate(histogram.counts):
        if bucket_count == 0:
            continue
        if cumulative + bucket_count >= rank:
            lower = histogram.bounds[index - 1] if index > 0 else 0.0
            upper = histogram.bounds[index] if index < len(histogram.bounds) else histogram.maximum
            lower = max(lower, histogram.minimum)
            upper = min(upper, histogram.maximum)
            fraction = (rank - cumulative) / bucket_count
            return lower + (upper - lower) * fraction
        cumulative += bucket_count
    return histogram.maximum


def histogram_to_dict(histogram: LatencyHistogram) -> dict[str, object]:
    """Return a JSON-ready mapping describing ``histogram``."""
    return {
        "bounds": list(histogram.bounds),
        "count": histogram.count,
        "counts": list(histogram.counts),
        "max": histogram.maximum,
        "min": histogram.minimum,
        "sum": histogram.total,
    }


def histogram_to_json(histogram: LatencyHistogram) -> str:
    """Serialize ``histogram`` to compact JSON with sorted keys."""
    if not isinstance(histogram, LatencyHistogram):
        raise TypeError("histogram_to_json expects a LatencyHistogram")
    return json.dumps(histogram_to_dict(histogram), sort_keys=True, separators=(",", ":"), allow_nan=False)


def histogram_from_dict(record: Mapping[str, object]) -> LatencyHistogram:
    """Rebuild a histogram from a mapping produced by ``histogram_to_dict``.

    Raises ``TypeError`` or ``ValueError`` for malformed records: missing or
    unknown keys, wrong types, or inconsistent counts.
    """
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        unknown = sorted(str(key) for key in keys - _RECORD_KEYS)
        raise ValueError(f"malformed record: missing={missing} unknown={unknown}")
    bounds = record["bounds"]
    counts = record["counts"]
    if not isinstance(bounds, list) or not isinstance(counts, list):
        raise TypeError("bounds and counts must be lists")
    minimum = record["min"]
    maximum = record["max"]
    histogram = LatencyHistogram(
        bounds=validate_bounds(bounds),
        counts=tuple(counts),
        total=_require_latency(record["sum"], "sum"),
        minimum=None if minimum is None else _require_latency(minimum, "min"),
        maximum=None if maximum is None else _require_latency(maximum, "max"),
    )
    declared = record["count"]
    if isinstance(declared, bool) or not isinstance(declared, int) or declared != histogram.count:
        raise ValueError("count does not match the sum of counts")
    return histogram
