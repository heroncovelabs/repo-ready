"""Aggregate numeric observations into cumulative histogram buckets.

The caller supplies strictly increasing, finite upper bounds.  Each bucket
counts the observations less than or equal to its bound (Prometheus ``le``
semantics), so counts are cumulative and non-decreasing.  A final overflow
bucket with bound ``math.inf`` always holds the total observation count.

Observations and bounds may be ``int``, ``float``, :class:`~decimal.Decimal`
or :class:`~fractions.Fraction`.  Every value is converted exactly to a
:class:`~fractions.Fraction` for comparison and summation, so the reported
sum is exact regardless of input order.  ``bool``, NaN and infinities are
rejected.  ``min`` and ``max`` are the original observation objects (the
first one seen wins ties) and are ``None`` when there are no observations.
Only the Python standard library is used.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Union

__all__ = [
    "HistogramBucket",
    "HistogramSnapshot",
    "Number",
    "aggregate_histogram",
]

Number = Union[int, float, Decimal, Fraction]


@dataclass(frozen=True)
class HistogramBucket:
    """One cumulative bucket: observations ``<= upper_bound``."""

    upper_bound: Number
    cumulative_count: int


@dataclass(frozen=True)
class HistogramSnapshot:
    """Result of :func:`aggregate_histogram`."""

    buckets: tuple[HistogramBucket, ...]
    count: int
    sum: Fraction
    min: Number | None
    max: Number | None


def _to_fraction(name: str, value: object) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, Fraction)):
        raise TypeError(
            f"{name} must be an int, float, Decimal or Fraction, got {type(value).__name__}"
        )
    if (isinstance(value, float) and not math.isfinite(value)) or (
        isinstance(value, Decimal) and not value.is_finite()
    ):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return Fraction(value)


def _validate_bounds(bounds: Sequence[Number]) -> list[Fraction]:
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence):
        raise TypeError(f"bounds must be a sequence of numbers, got {type(bounds).__name__}")
    exact: list[Fraction] = []
    for index, bound in enumerate(bounds):
        value = _to_fraction(f"bounds[{index}]", bound)
        if exact and value <= exact[-1]:
            raise ValueError(
                f"bounds must be strictly increasing: bounds[{index}]={bound!r} "
                f"is not greater than bounds[{index - 1}]={bounds[index - 1]!r}"
            )
        exact.append(value)
    return exact


def aggregate_histogram(
    observations: Iterable[Number], bounds: Sequence[Number]
) -> HistogramSnapshot:
    """Bucket ``observations`` against ``bounds`` and return exact statistics.

    Raises :class:`TypeError` for non-numeric inputs or wrong container types
    and :class:`ValueError` for non-finite values or bounds that are not
    strictly increasing.  The input is fully validated before any result is
    returned.
    """
    exact_bounds = _validate_bounds(bounds)
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Iterable):
        raise TypeError(
            f"observations must be an iterable of numbers, got {type(observations).__name__}"
        )

    per_bucket = [0] * (len(exact_bounds) + 1)
    total = Fraction(0)
    count = 0
    low: Number | None = None
    high: Number | None = None
    low_exact = high_exact = Fraction(0)

    for index, observation in enumerate(observations):
        value = _to_fraction(f"observations[{index}]", observation)
        per_bucket[bisect_left(exact_bounds, value)] += 1
        total += value
        count += 1
        if low is None or value < low_exact:
            low, low_exact = observation, value
        if high is None or value > high_exact:
            high, high_exact = observation, value

    buckets: list[HistogramBucket] = []
    running = 0
    for bound, bucket_count in zip([*bounds, math.inf], per_bucket):
        running += bucket_count
        buckets.append(HistogramBucket(upper_bound=bound, cumulative_count=running))

    return HistogramSnapshot(
        buckets=tuple(buckets), count=count, sum=total, min=low, max=high
    )
