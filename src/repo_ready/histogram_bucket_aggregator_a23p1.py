"""Deterministic cumulative histogram aggregation with exact statistics.

``aggregate_histogram`` counts numeric observations into caller-defined
cumulative buckets.  A bucket with upper bound ``b`` counts every observation
``<= b``, and a final ``math.inf`` bucket is always appended, so its count
equals the total count.

Observations and bounds are finite ``int`` or ``float`` values (``bool`` is
rejected).  ``sum``, ``min`` and ``max`` are returned as
:class:`fractions.Fraction`, which holds the exact value of every input without
rounding or overflow.  A float contributes its exact binary value, so ``0.1``
is not the same as ``Fraction(1, 10)``.  Output is independent of observation
ordering, and no input values are echoed into error messages.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class HistogramBucket:
    """One cumulative bucket: observations less than or equal to the bound."""

    upper_bound: int | float
    cumulative_count: int


@dataclass(frozen=True)
class HistogramSummary:
    """Result of :func:`aggregate_histogram`.

    ``buckets`` follows the order of the bounds and ends with the ``math.inf``
    bucket.  ``min`` and ``max`` are ``None`` when there are no observations.
    """

    buckets: tuple[HistogramBucket, ...]
    count: int
    sum: Fraction
    min: Fraction | None
    max: Fraction | None


def aggregate_histogram(
    observations: Iterable[int | float], bounds: Sequence[int | float]
) -> HistogramSummary:
    """Aggregate ``observations`` into cumulative buckets defined by ``bounds``.

    ``bounds`` must be finite and strictly increasing; it may be empty, which
    leaves only the ``math.inf`` bucket.  ``observations`` may be any iterable,
    including a one-shot generator.

    Raises ``TypeError`` if ``bounds`` is not a sequence, ``observations`` is
    not an iterable (strings, bytes and mappings are rejected), or any element
    is not an ``int`` or ``float``.  Raises ``ValueError`` if any element is
    NaN or infinite, or if ``bounds`` is not strictly increasing.
    """
    if isinstance(bounds, (str, bytes, bytearray)) or not isinstance(bounds, Sequence):
        raise TypeError("bounds must be a sequence of numbers")
    if isinstance(observations, (str, bytes, bytearray, Mapping)) or not isinstance(
        observations, Iterable
    ):
        raise TypeError("observations must be an iterable of numbers")

    limits = tuple(bounds)
    for index, bound in enumerate(limits):
        _check_number(bound, f"bounds[{index}]")
        if index and bound <= limits[index - 1]:
            raise ValueError(f"bounds[{index}] must be greater than the previous bound")

    # One slot per bound plus the overflow slot; made cumulative afterwards.
    slots = [0] * (len(limits) + 1)
    count = 0
    total = Fraction(0)
    lowest: Fraction | None = None
    highest: Fraction | None = None

    for index, value in enumerate(observations):
        _check_number(value, f"observations[{index}]")
        exact = Fraction(value)
        slots[bisect_left(limits, value)] += 1
        count += 1
        total += exact
        lowest = exact if lowest is None else min(lowest, exact)
        highest = exact if highest is None else max(highest, exact)

    buckets = []
    running = 0
    for upper_bound, slot in zip((*limits, math.inf), slots):
        running += slot
        buckets.append(HistogramBucket(upper_bound, running))

    return HistogramSummary(
        buckets=tuple(buckets),
        count=count,
        sum=total,
        min=lowest,
        max=highest,
    )


def _check_number(value: object, label: str) -> None:
    """Raise unless ``value`` is a finite, non-boolean ``int`` or ``float``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be an int or float")
    # Integers are always finite; converting huge ones to float would overflow.
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
