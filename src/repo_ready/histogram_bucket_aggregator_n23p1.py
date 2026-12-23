"""Exact cumulative histogram aggregation over caller-defined buckets.

Observations and bucket upper bounds may be ``int``, ``float``,
``fractions.Fraction`` or ``decimal.Decimal`` values (``bool`` is rejected).
Each bucket counts the observations less than or equal to its upper bound, so
counts are cumulative.  Observations above the last bound appear in no bucket
but still contribute to ``count``, ``total``, ``minimum`` and ``maximum``.

The sum is accumulated as a ``Fraction``, so it carries no rounding error: a
``float`` contributes its exact binary value (``0.1`` is not ``1/10``).
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import accumulate

Number = int | float | Fraction | Decimal


@dataclass(frozen=True)
class Bucket:
    """One cumulative bucket: ``count`` observations are ``<= upper_bound``."""

    upper_bound: Number
    count: int


@dataclass(frozen=True)
class Histogram:
    """Result of :func:`aggregate_histogram`.

    ``buckets`` follows the order of the bounds.  ``minimum`` and ``maximum``
    are the observed values themselves (the first one seen among equal values),
    or ``None`` when there are no observations.
    """

    buckets: tuple[Bucket, ...]
    count: int
    total: Fraction
    minimum: Number | None
    maximum: Number | None


def aggregate_histogram(
    observations: Iterable[Number], bounds: Sequence[Number]
) -> Histogram:
    """Aggregate ``observations`` into cumulative buckets defined by ``bounds``.

    ``bounds`` must be a non-empty, strictly increasing sequence of upper
    bounds; infinite bounds are allowed, NaN is not.  ``observations`` may be
    any iterable (consumed once) of finite numbers and may be empty.

    Raises ``TypeError`` if either argument has the wrong container type or
    holds a non-numeric value, and ``ValueError`` if ``bounds`` is empty, not
    strictly increasing or contains NaN, or an observation is NaN or infinite.
    """
    limits = _validate_bounds(bounds)
    if isinstance(observations, (str, bytes, bytearray, Mapping)) or not isinstance(
        observations, Iterable
    ):
        raise TypeError("observations must be an iterable of numbers")

    # The extra slot collects observations above the last bound.
    per_bucket = [0] * (len(limits) + 1)
    count = 0
    total = Fraction(0)
    minimum: Number | None = None
    maximum: Number | None = None

    for index, value in enumerate(observations):
        _require_number(value, f"observations[{index}]")
        if not _is_finite(value):
            raise ValueError(f"observations[{index}] must be finite")
        per_bucket[bisect_left(limits, value)] += 1
        count += 1
        total += Fraction(value)
        if minimum is None or value < minimum:
            minimum = value
        if maximum is None or value > maximum:
            maximum = value

    return Histogram(
        buckets=tuple(
            Bucket(upper_bound=limit, count=running)
            for limit, running in zip(limits, accumulate(per_bucket))
        ),
        count=count,
        total=total,
        minimum=minimum,
        maximum=maximum,
    )


def _validate_bounds(bounds: Sequence[Number]) -> tuple[Number, ...]:
    """Return ``bounds`` as a tuple after checking type, content and order."""
    if isinstance(bounds, (str, bytes, bytearray)) or not isinstance(bounds, Sequence):
        raise TypeError("bounds must be a sequence of numbers")
    limits = tuple(bounds)
    if not limits:
        raise ValueError("bounds must not be empty")
    for index, limit in enumerate(limits):
        _require_number(limit, f"bounds[{index}]")
        if _is_nan(limit):
            raise ValueError(f"bounds[{index}] must not be NaN")
        if index and limit <= limits[index - 1]:
            raise ValueError("bounds must be strictly increasing")
    return limits


def _require_number(value: object, label: str) -> None:
    """Raise ``TypeError`` unless ``value`` is a supported number."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, Fraction, Decimal)
    ):
        raise TypeError(f"{label} must be an int, float, Fraction or Decimal")


def _is_nan(value: Number) -> bool:
    """Whether a supported number is NaN."""
    if isinstance(value, Decimal):
        return value.is_nan()
    return isinstance(value, float) and math.isnan(value)


def _is_finite(value: Number) -> bool:
    """Whether a supported number is neither NaN nor infinite."""
    if isinstance(value, Decimal):
        return value.is_finite()
    # int and Fraction are always finite and may be too large for a float.
    return not isinstance(value, float) or math.isfinite(value)
