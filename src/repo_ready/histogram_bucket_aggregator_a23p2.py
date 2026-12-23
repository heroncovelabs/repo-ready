"""Aggregate numeric observations into caller-defined cumulative histogram buckets.

Pure standard library.  :func:`aggregate_histogram` takes an iterable of real
numbers and a strictly increasing sequence of finite bucket upper bounds, and
returns a :class:`HistogramSummary` with:

- ``buckets``: one :class:`BucketCount` per bound, in bound order.  Each
  ``cumulative_count`` is the number of observations ``<=`` that bound (the
  Prometheus ``le`` convention).  The implicit ``+Inf`` bucket is always equal
  to ``count`` and is therefore not stored separately.
- ``count``: the number of observations.
- ``total``: the sum of all observations, computed with :func:`math.fsum`, which
  is exactly rounded and therefore independent of observation order.
- ``minimum`` / ``maximum``: the smallest and largest observation, or ``None``
  when there are no observations.

Invalid input raises :class:`ValueError`: a bound or observation that is not an
int/float (booleans are rejected), is NaN or infinite, an empty or non-increasing
bounds sequence.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = ["BucketCount", "HistogramSummary", "aggregate_histogram"]


@dataclass(frozen=True)
class BucketCount:
    """A cumulative bucket: observations ``<= upper_bound``."""

    upper_bound: float
    cumulative_count: int


@dataclass(frozen=True)
class HistogramSummary:
    """Cumulative histogram plus exact count, sum and min/max."""

    buckets: tuple[BucketCount, ...]
    count: int
    total: float
    minimum: float | None
    maximum: float | None


def _number(value: object, field: str) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return value


def _bounds(bounds: Sequence[float]) -> tuple[float | int, ...]:
    if isinstance(bounds, (str, bytes)):
        raise ValueError("bounds must be a sequence of numbers")
    checked = tuple(_number(b, "bound") for b in bounds)
    if not checked:
        raise ValueError("at least one bucket bound is required")
    for previous, current in zip(checked, checked[1:]):
        if current <= previous:
            raise ValueError(
                f"bounds must be strictly increasing, got {current!r} after {previous!r}"
            )
    return checked


def aggregate_histogram(
    observations: Iterable[float | int], bounds: Sequence[float | int]
) -> HistogramSummary:
    """Bucket ``observations`` into cumulative ``bounds`` with count, sum and min/max.

    Raises :class:`ValueError` when ``bounds`` is empty, not strictly increasing,
    or contains a non-finite or non-numeric value, or when an observation is
    non-finite or non-numeric.
    """
    upper_bounds = _bounds(bounds)
    # per_slot[i] counts observations whose first bound >= value is upper_bounds[i];
    # the last slot counts values above every bound (the +Inf overflow).
    per_slot = [0] * (len(upper_bounds) + 1)
    values: list[float | int] = []
    for raw in observations:
        value = _number(raw, "observation")
        values.append(value)
        per_slot[bisect_left(upper_bounds, value)] += 1

    buckets: list[BucketCount] = []
    running = 0
    for bound, slot_count in zip(upper_bounds, per_slot):
        running += slot_count
        buckets.append(BucketCount(upper_bound=bound, cumulative_count=running))

    return HistogramSummary(
        buckets=tuple(buckets),
        count=len(values),
        total=math.fsum(values),
        minimum=min(values) if values else None,
        maximum=max(values) if values else None,
    )
