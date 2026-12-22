"""Aggregate numeric observations into cumulative histogram buckets.

Callers define the inclusive upper bounds; :func:`aggregate_histogram` returns
a :class:`HistogramReport` with cumulative counts (Prometheus ``le`` style,
plus a final ``+Inf`` bucket), the exact observation count, an exact sum and
the minimum and maximum.  The sum is accumulated with rational arithmetic and
rounded to a float only once, so it does not depend on observation order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

INF_LABEL = "+Inf"


@dataclass(frozen=True)
class HistogramReport:
    """Result: ``buckets`` is a tuple of ``(label, cumulative_count)``."""

    buckets: tuple[tuple[str, int], ...]
    count: int
    sum: float
    min: float | None
    max: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "buckets": [{"le": label, "count": n} for label, n in self.buckets],
            "count": self.count,
            "sum": self.sum,
            "min": self.min,
            "max": self.max,
        }


def _check_number(value: object, what: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a number, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{what} must be finite")
    return value


def validate_bounds(bounds: Sequence[float]) -> tuple[float, ...]:
    """Return bounds as a tuple; they must be finite and strictly increasing."""
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Iterable):
        raise TypeError("bounds must be a sequence of numbers")
    result = tuple(_check_number(b, f"bound {i}") for i, b in enumerate(bounds))
    for prev, cur in zip(result, result[1:]):
        if cur <= prev:
            raise ValueError("bounds must be strictly increasing")
    return result


def _label(bound: int | float) -> str:
    return repr(float(bound)) if isinstance(bound, float) else str(bound)


def aggregate_histogram(
    observations: Iterable[float], bounds: Sequence[float]
) -> HistogramReport:
    """Bucket ``observations`` into cumulative buckets with upper ``bounds``.

    A value ``v`` falls in every bucket whose bound satisfies ``v <= bound``
    (and always in ``+Inf``).  Non-numeric, bool, NaN or infinite observations
    raise ``TypeError`` / ``ValueError``.
    """
    edges = validate_bounds(bounds)
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Iterable):
        raise TypeError("observations must be an iterable of numbers")
    per_bucket = [0] * (len(edges) + 1)
    total = Fraction(0)
    count = 0
    lo: int | float | None = None
    hi: int | float | None = None
    for i, raw in enumerate(observations):
        v = _check_number(raw, f"observation {i}")
        # first bound with v <= bound (binary search)
        a, b = 0, len(edges)
        while a < b:
            mid = (a + b) // 2
            if v <= edges[mid]:
                b = mid
            else:
                a = mid + 1
        per_bucket[a] += 1
        total += Fraction(v)
        count += 1
        if lo is None or v < lo:
            lo = v
        if hi is None or v > hi:
            hi = v
    cumulative: list[tuple[str, int]] = []
    running = 0
    for label, n in zip([_label(e) for e in edges] + [INF_LABEL], per_bucket):
        running += n
        cumulative.append((label, running))
    return HistogramReport(
        buckets=tuple(cumulative),
        count=count,
        sum=float(total),
        min=None if lo is None else float(lo),
        max=None if hi is None else float(hi),
    )
