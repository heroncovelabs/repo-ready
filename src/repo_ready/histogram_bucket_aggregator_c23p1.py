"""Cumulative histogram aggregation over caller-defined bucket bounds.

A :class:`HistogramBucketAggregator` is built from a strictly increasing
sequence of finite upper bounds.  Each :meth:`~HistogramBucketAggregator.observe`
call records one finite number and updates:

* a cumulative count per bucket: a bucket with upper bound ``b`` counts every
  observation ``v`` with ``v <= b``;
* the total observation ``count``;
* the exact ``total`` (sum), kept as a :class:`fractions.Fraction` so that
  float observations are summed without rounding error;
* the ``minimum`` and ``maximum`` observed values.

Observations above the largest bound are counted only in ``count``.  Invalid
bounds or observations raise :class:`HistogramBucketError`.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

Number = int | float


class HistogramBucketError(ValueError):
    """Raised for invalid bucket bounds or observations."""


@dataclass(frozen=True)
class BucketCount:
    """Cumulative count of observations less than or equal to ``upper_bound``."""

    upper_bound: Number
    cumulative_count: int


@dataclass(frozen=True)
class HistogramSnapshot:
    """Immutable view of an aggregator at a point in time.

    ``buckets`` is ordered by ascending upper bound.  ``count`` includes every
    observation, including those above the largest bound.  ``total`` is the
    exact sum of all observations.  ``minimum`` and ``maximum`` are ``None``
    while no observation has been recorded.
    """

    buckets: tuple[BucketCount, ...]
    count: int
    total: Fraction
    minimum: Number | None
    maximum: Number | None


class HistogramBucketAggregator:
    """Aggregate finite numbers into cumulative buckets.

    ``upper_bounds`` must be a non-empty sequence of finite ``int`` or ``float``
    values in strictly increasing order.  ``bool`` values are rejected.
    """

    def __init__(self, upper_bounds: Iterable[Number]) -> None:
        self.upper_bounds: tuple[Number, ...] = _validate_bounds(upper_bounds)
        # _bucket_hits[i] counts observations whose smallest qualifying bound is upper_bounds[i].
        self._bucket_hits: list[int] = [0] * len(self.upper_bounds)
        self._count: int = 0
        self._total: Fraction = Fraction(0)
        self._minimum: Number | None = None
        self._maximum: Number | None = None

    def observe(self, value: Number) -> None:
        """Record one finite number."""
        number = _validate_observation(value)
        index = bisect_left(self.upper_bounds, number)
        if index < len(self.upper_bounds):
            self._bucket_hits[index] += 1
        self._count += 1
        self._total += Fraction(number)
        if self._minimum is None or number < self._minimum:
            self._minimum = number
        if self._maximum is None or number > self._maximum:
            self._maximum = number

    def observe_many(self, values: Iterable[Number]) -> None:
        """Record every value in ``values`` in order.

        Validation is applied per value; values before an invalid one remain
        recorded.
        """
        for value in values:
            self.observe(value)

    def snapshot(self) -> HistogramSnapshot:
        """Return the cumulative bucket counts and running totals."""
        buckets: list[BucketCount] = []
        running = 0
        for bound, hits in zip(self.upper_bounds, self._bucket_hits, strict=True):
            running += hits
            buckets.append(BucketCount(upper_bound=bound, cumulative_count=running))
        return HistogramSnapshot(
            buckets=tuple(buckets),
            count=self._count,
            total=self._total,
            minimum=self._minimum,
            maximum=self._maximum,
        )


def _validate_bounds(upper_bounds: Iterable[Number]) -> tuple[Number, ...]:
    if isinstance(upper_bounds, (str, bytes)):
        raise HistogramBucketError("upper_bounds must be a sequence of numbers")
    try:
        bounds = tuple(upper_bounds)
    except TypeError:
        raise HistogramBucketError("upper_bounds must be a sequence of numbers") from None
    if not bounds:
        raise HistogramBucketError("upper_bounds must contain at least one bound")
    for bound in bounds:
        _require_finite_number(bound, "bucket upper bound")
    for previous, current in zip(bounds, bounds[1:]):
        if current <= previous:
            raise HistogramBucketError(
                f"upper_bounds must be strictly increasing: {previous!r} is followed by {current!r}"
            )
    return bounds


def _validate_observation(value: Number) -> Number:
    return _require_finite_number(value, "observation")


def _require_finite_number(value: object, what: str) -> Number:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HistogramBucketError(f"{what} must be an int or float, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise HistogramBucketError(f"{what} must be finite, got {value!r}")
    return value
