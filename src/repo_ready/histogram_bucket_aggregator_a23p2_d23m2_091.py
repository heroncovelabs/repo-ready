"""Aggregate numeric observations into cumulative histogram buckets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple, Union

Number = Union[int, float]


class HistogramError(ValueError):
    """Raised for invalid bounds or observations."""


def _check_number(value: object, what: str) -> Number:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HistogramError(f"{what} must be a real number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise HistogramError(f"{what} must be finite, got {value!r}")
    return value


def validate_bounds(bounds: Sequence[Number]) -> Tuple[Number, ...]:
    """Return bounds as a tuple; they must be finite and strictly increasing."""
    if isinstance(bounds, (str, bytes)):
        raise HistogramError("bounds must be a sequence of numbers")
    try:
        items = list(bounds)
    except TypeError as exc:
        raise HistogramError("bounds must be a sequence of numbers") from exc
    checked = [_check_number(b, "bound") for b in items]
    for prev, cur in zip(checked, checked[1:]):
        if cur <= prev:
            raise HistogramError("bounds must be strictly increasing")
    return tuple(checked)


@dataclass(frozen=True)
class HistogramResult:
    """Cumulative histogram: counts[i] is the number of values <= bounds[i].

    The final entry of ``counts`` is the implicit +Inf bucket (== ``count``).
    """

    bounds: Tuple[Number, ...]
    counts: Tuple[int, ...]
    count: int
    total: Number
    minimum: Optional[Number]
    maximum: Optional[Number]

    def to_dict(self) -> dict:
        buckets = [{"le": b, "count": c} for b, c in zip(self.bounds, self.counts)]
        buckets.append({"le": "+Inf", "count": self.counts[-1]})
        return {
            "buckets": buckets,
            "count": self.count,
            "sum": self.total,
            "min": self.minimum,
            "max": self.maximum,
        }


def aggregate(values: Iterable[Number], bounds: Sequence[Number]) -> HistogramResult:
    """Aggregate ``values`` into cumulative buckets defined by ``bounds``."""
    upper = validate_bounds(bounds)
    if isinstance(values, (str, bytes)):
        raise HistogramError("values must be an iterable of numbers")
    try:
        observed = [_check_number(v, "value") for v in values]
    except TypeError as exc:
        raise HistogramError("values must be an iterable of numbers") from exc

    per_bucket = [0] * (len(upper) + 1)
    for v in observed:
        idx = len(upper)
        for i, b in enumerate(upper):
            if v <= b:
                idx = i
                break
        per_bucket[idx] += 1
    counts = []
    running = 0
    for n in per_bucket:
        running += n
        counts.append(running)

    if any(isinstance(v, float) for v in observed):
        total: Number = math.fsum(observed)
    else:
        total = sum(observed)
    return HistogramResult(
        bounds=upper,
        counts=tuple(counts),
        count=len(observed),
        total=total,
        minimum=min(observed) if observed else None,
        maximum=max(observed) if observed else None,
    )
