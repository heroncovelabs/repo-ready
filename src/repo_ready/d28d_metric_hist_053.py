"""Fixed-bucket latency histograms with non-cumulative counts.

Latency and bucket bounds are in milliseconds. Each bound is inclusive:
the first bucket is [0, bounds[0]], later buckets are (previous, bound],
and the final bucket contains values strictly above the last bound.
"""

from __future__ import annotations

import json
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from math import isfinite
from typing import TypeAlias

__all__ = ["DEFAULT_BOUNDS", "Histogram", "LatencyRecord", "build_histogram"]

LatencyRecord: TypeAlias = int | float | Mapping[str, object]
DEFAULT_BOUNDS = (1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0)

def _nonnegative_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite non-negative number") from exc
    if not isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return 0.0 if number == 0 else number

def _items(values: Iterable[object], name: str) -> Iterable[object]:
    if isinstance(values, (str, bytes, bytearray, memoryview, Mapping)):
        raise ValueError(f"{name} must be an iterable of items")
    try:
        return iter(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be an iterable of items") from exc

def _validated_bounds(bounds: Iterable[int | float]) -> tuple[float, ...]:
    if isinstance(bounds, Set):
        raise ValueError("bounds must be ordered")
    result = tuple(
        _nonnegative_number(value, f"bounds[{index}]")
        for index, value in enumerate(_items(bounds, "bounds"))
    )
    if not result or result[0] == 0 or any(
        left >= right for left, right in zip(result, result[1:])
    ):
        raise ValueError("bounds must be non-empty, positive, and strictly increasing")
    return result

@dataclass(frozen=True)
class Histogram:
    """An immutable histogram snapshot, including the observed extrema.

    ``counts`` has exactly one more item than ``bounds``. The last count
    is the overflow count. An empty histogram has ``None`` for both extrema.
    """

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        bounds = _validated_bounds(self.bounds)
        if isinstance(self.counts, Set):
            raise ValueError("counts must be ordered")
        counts = tuple(_items(self.counts, "counts"))
        if len(counts) != len(bounds) + 1:
            raise ValueError("counts must have one entry per bound plus overflow")
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("counts must be non-negative integers")

        total = sum(counts)
        minimum, maximum = self.minimum, self.maximum
        if total == 0:
            if minimum is not None or maximum is not None:
                raise ValueError("an empty histogram cannot have extrema")
        else:
            minimum = _nonnegative_number(minimum, "minimum")
            maximum = _nonnegative_number(maximum, "maximum")
            if minimum > maximum or (total == 1 and minimum != maximum):
                raise ValueError("extrema are inconsistent with the sample count")
            first = next(i for i, count in enumerate(counts) if count)
            last = len(counts) - 1 - next(
                i for i, count in enumerate(reversed(counts)) if count
            )
            if bisect_left(bounds, minimum) != first or bisect_left(bounds, maximum) != last:
                raise ValueError("extrema must fall in the first and last occupied buckets")

        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    @property
    def total(self) -> int:
        """Return the number of observations, including overflow."""
        return sum(self.counts)

    def percentile(self, p: int | float) -> float | None:
        """Estimate percentile ``p`` (0–100), or return None if empty.

        Endpoints return the observed extrema. For interior percentiles,
        rank is ``p * total / 100``. Interpolate uniformly inside the
        first occupied bucket whose cumulative count reaches that rank.
        Interpolation stays within the observed range, so the overflow
        bucket uses the observed maximum as its upper endpoint.
        """
        p = _nonnegative_number(p, "percentile")
        if p > 100:
            raise ValueError("percentile must be between 0 and 100")
        minimum, maximum = self.minimum, self.maximum
        if minimum is None or maximum is None:
            return None
        if p == 0:
            return minimum
        if p == 100:
            return maximum

        numerator, denominator = p.as_integer_ratio()
        rank_numerator = numerator * self.total
        rank_denominator = denominator * 100
        preceding = 0
        for index, count in enumerate(self.counts):
            cumulative = preceding + count
            if count and rank_numerator <= cumulative * rank_denominator:
                lower = max(minimum, self.bounds[index - 1] if index else 0.0)
                upper = min(maximum, self.bounds[index]) if index < len(self.bounds) else maximum
                offset = rank_numerator - preceding * rank_denominator
                fraction = offset / (count * rank_denominator)
                return min(upper, lower + (upper - lower) * fraction)
            preceding = cumulative
        raise AssertionError("valid percentile rank must fall in an occupied bucket")

    def merge(self, other: Histogram) -> Histogram:
        """Return a new histogram with both sets of observations."""
        if not isinstance(other, Histogram):
            raise ValueError("other must be a Histogram")
        if self.bounds != other.bounds:
            raise ValueError("cannot merge histograms with different bounds")
        return Histogram(
            self.bounds,
            tuple(left + right for left, right in zip(self.counts, other.counts)),
            min((v for v in (self.minimum, other.minimum) if v is not None), default=None),
            max((v for v in (self.maximum, other.maximum) if v is not None), default=None),
        )

    def to_json(self) -> str:
        """Export a compact, deterministic JSON object with sorted keys."""
        return json.dumps(
            {
                "bounds": self.bounds,
                "counts": self.counts,
                "maximum": self.maximum,
                "minimum": self.minimum,
                "total": self.total,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

def build_histogram(
    records: Iterable[LatencyRecord], bounds: Iterable[int | float] = DEFAULT_BOUNDS
) -> Histogram:
    """Build a histogram from a single pass over ``records``.

    Each record is a latency number or a mapping with a numeric ``latency_ms``
    field. Other mapping fields are ignored. Invalid records raise ValueError
    identifying the zero-based record index.
    """
    edges = _validated_bounds(bounds)
    counts = [0] * (len(edges) + 1)
    minimum: float | None = None
    maximum: float | None = None
    for index, record in enumerate(_items(records, "records")):
        name = f"record {index}"
        if isinstance(record, Mapping):
            if "latency_ms" not in record:
                raise ValueError(f"{name} is missing latency_ms")
            value = _nonnegative_number(record["latency_ms"], f"{name}.latency_ms")
        else:
            value = _nonnegative_number(record, name)
        counts[bisect_left(edges, value)] += 1
        minimum = value if minimum is None else min(minimum, value)
        maximum = value if maximum is None else max(maximum, value)
    return Histogram(edges, tuple(counts), minimum, maximum)
