"""Deterministic fixed-bucket latency histogram (variant d28d-123).

Pure standard library.  :func:`build_histogram` sorts latency samples into
buckets defined by strictly increasing, positive upper ``bounds``:

- bucket ``0`` holds samples in ``[0, bounds[0]]``;
- bucket ``i`` holds samples in ``(bounds[i - 1], bounds[i]]``;
- a final overflow bucket holds samples above ``bounds[-1]``.

A :class:`LatencyHistogram` is immutable.  :func:`percentile` estimates a
percentile by linear interpolation inside the bucket holding the requested
rank, with bucket edges clamped to the observed minimum and maximum so the
estimate never leaves the observed range.  :func:`merge_histograms` combines
histograms that share the same bounds, and :func:`histogram_to_json` exports
a histogram as canonical JSON (sorted keys, fixed separators).

Samples must be finite, non-negative real numbers; booleans, ``NaN``,
infinities and non-numeric records are rejected with ``TypeError`` or
``ValueError``.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

__all__ = [
    "LatencyHistogram",
    "build_histogram",
    "histogram_to_dict",
    "histogram_to_json",
    "merge_histograms",
    "percentile",
]


def _check_number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{what} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {number!r}")
    if number < 0:
        raise ValueError(f"{what} must be non-negative, got {number!r}")
    return number


def _check_bounds(bounds: Iterable[object]) -> tuple[float, ...]:
    if isinstance(bounds, (str, bytes)):
        raise TypeError("bounds must be a sequence of numbers, not a string")
    checked = tuple(_check_number(bound, "bound") for bound in bounds)
    if not checked:
        raise ValueError("bounds must not be empty")
    if checked[0] <= 0:
        raise ValueError("bounds must be positive")
    for previous, current in zip(checked, checked[1:]):
        if current <= previous:
            raise ValueError("bounds must be strictly increasing")
    return checked


@dataclass(frozen=True)
class LatencyHistogram:
    """Bucket counts plus summary statistics for a set of latency samples.

    ``counts`` has one entry per bound plus a trailing overflow bucket.
    ``minimum`` and ``maximum`` are ``None`` exactly when ``count`` is zero.
    """

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    total: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bounds", _check_bounds(self.bounds))
        counts = tuple(self.counts)
        if len(counts) != len(self.bounds) + 1:
            raise ValueError("counts must have one entry per bound plus an overflow bucket")
        for count in counts:
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("counts must be non-negative integers")
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "total", _check_number(self.total, "total"))
        if sum(counts) == 0:
            if self.minimum is not None or self.maximum is not None or self.total:
                raise ValueError("an empty histogram has no total, minimum or maximum")
            return
        if self.minimum is None or self.maximum is None:
            raise ValueError("a non-empty histogram needs a minimum and maximum")
        minimum = _check_number(self.minimum, "minimum")
        maximum = _check_number(self.maximum, "maximum")
        if minimum > maximum:
            raise ValueError("minimum must not exceed maximum")
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    @property
    def count(self) -> int:
        """Number of samples recorded."""
        return sum(self.counts)


def build_histogram(samples: Iterable[object], bounds: Sequence[object]) -> LatencyHistogram:
    """Build a histogram of ``samples`` over the bucket upper ``bounds``."""
    checked_bounds = _check_bounds(bounds)
    counts = [0] * (len(checked_bounds) + 1)
    values = [_check_number(sample, f"sample {index}") for index, sample in enumerate(samples)]
    for value in values:
        counts[bisect_left(checked_bounds, value)] += 1
    return LatencyHistogram(
        checked_bounds,
        tuple(counts),
        math.fsum(values),
        min(values, default=None),
        max(values, default=None),
    )


def percentile(histogram: LatencyHistogram, p: float) -> float | None:
    """Estimate the ``p``-th percentile (``0 <= p <= 100``) of ``histogram``.

    Returns ``None`` for an empty histogram.
    """
    if isinstance(p, bool) or not isinstance(p, Real):
        raise TypeError(f"percentile must be a real number, got {type(p).__name__}")
    if not 0 <= p <= 100:
        raise ValueError(f"percentile must be between 0 and 100, got {p!r}")
    if histogram.minimum is None or histogram.maximum is None:
        return None
    if p == 0:
        return histogram.minimum
    rank = histogram.count * p / 100
    cumulative = 0
    for index, bucket_count in enumerate(histogram.counts):
        if bucket_count and cumulative + bucket_count >= rank:
            lower_edge = histogram.bounds[index - 1] if index else 0.0
            upper_edge = (
                histogram.bounds[index] if index < len(histogram.bounds) else histogram.maximum
            )
            lower = max(lower_edge, histogram.minimum)
            upper = min(upper_edge, histogram.maximum)
            return lower + (upper - lower) * (rank - cumulative) / bucket_count
        cumulative += bucket_count
    return histogram.maximum


def merge_histograms(histograms: Iterable[LatencyHistogram]) -> LatencyHistogram:
    """Combine histograms that share identical bounds into one."""
    items = list(histograms)
    if not items:
        raise ValueError("at least one histogram is required to merge")
    for item in items:
        if not isinstance(item, LatencyHistogram):
            raise TypeError(f"cannot merge {type(item).__name__}")
    bounds = items[0].bounds
    for item in items:
        if item.bounds != bounds:
            raise ValueError("cannot merge histograms with different bounds")
    counts = tuple(sum(column) for column in zip(*(item.counts for item in items)))
    minimums = [item.minimum for item in items if item.minimum is not None]
    maximums = [item.maximum for item in items if item.maximum is not None]
    return LatencyHistogram(
        bounds,
        counts,
        math.fsum(item.total for item in items),
        min(minimums) if minimums else None,
        max(maximums) if maximums else None,
    )


def histogram_to_dict(histogram: LatencyHistogram) -> dict[str, Any]:
    """Return a JSON-ready mapping; the overflow bucket's ``le`` is ``"+Inf"``."""
    edges: list[float | str] = [*histogram.bounds, "+Inf"]
    return {
        "buckets": [
            {"le": edge, "count": count} for edge, count in zip(edges, histogram.counts)
        ],
        "count": histogram.count,
        "max": histogram.maximum,
        "min": histogram.minimum,
        "sum": histogram.total,
    }


def histogram_to_json(histogram: LatencyHistogram) -> str:
    """Export ``histogram`` as canonical JSON with sorted keys."""
    return json.dumps(histogram_to_dict(histogram), sort_keys=True, separators=(",", ":"))
