"""Deterministic fixed-bucket latency histogram (variant d28d-143).

Pure standard library.  A :class:`FixedBucketHistogram` is created with a
strictly increasing sequence of finite, positive upper bounds ``b0 < b1 < ...
< bn-1``.  It keeps ``n + 1`` buckets:

- bucket 0 covers ``[0, b0)``;
- bucket ``i`` covers ``[b(i-1), bi)``;
- the last bucket (index ``n``) is the overflow bucket ``[b(n-1), +inf)``.

Values are recorded as non-negative finite numbers.  :meth:`percentile`
interpolates linearly inside the bucket that holds the requested rank; ranks
that fall into the overflow bucket have no upper edge, so they are reported
at its lower edge ``bn-1``.  :meth:`merge` adds the counts of two histograms
with identical bounds, and :meth:`to_dict` / :meth:`to_json` export the state
with a fixed key order so the output is byte-for-byte reproducible.

Invalid arguments raise :class:`TypeError` when the type is wrong and
:class:`ValueError` when the value is of the right type but unusable (NaN,
infinite, negative, out of range, or inconsistent bounds).
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "FixedBucketHistogram",
    "HistogramBucket",
]


@dataclass(frozen=True)
class HistogramBucket:
    """One bucket: ``[lower, upper)`` with ``upper`` ``None`` for overflow."""

    lower: float
    upper: float | None
    count: int


def _as_finite_float(value: object, name: str) -> float:
    """Return ``value`` as a finite float, validating type and range first."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:  # huge ints do not fit in a float
        raise ValueError(f"{name} is out of range: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _as_count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _validate_bounds(bounds: object) -> tuple[float, ...]:
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence):
        raise TypeError("bounds must be a sequence of numbers")
    if len(bounds) == 0:
        raise ValueError("bounds must not be empty")
    result: list[float] = []
    for index, raw in enumerate(bounds):
        value = _as_finite_float(raw, f"bounds[{index}]")
        if value <= 0.0:
            raise ValueError(f"bounds[{index}] must be positive, got {raw!r}")
        if result and value <= result[-1]:
            raise ValueError("bounds must be strictly increasing")
        result.append(value)
    return tuple(result)


class FixedBucketHistogram:
    """Mutable histogram over fixed, strictly increasing bucket bounds."""

    __slots__ = ("_bounds", "_counts")

    def __init__(self, bounds: Sequence[float]) -> None:
        self._bounds: tuple[float, ...] = _validate_bounds(bounds)
        self._counts: list[int] = [0] * (len(self._bounds) + 1)

    @property
    def bounds(self) -> tuple[float, ...]:
        """The finite upper bounds, in increasing order."""
        return self._bounds

    @property
    def total(self) -> int:
        """Number of recorded values."""
        return sum(self._counts)

    def record(self, value: object) -> None:
        """Record one non-negative finite latency value."""
        number = _as_finite_float(value, "value")
        if number < 0.0:
            raise ValueError(f"value must be non-negative, got {value!r}")
        self._counts[bisect_right(self._bounds, number)] += 1

    def record_many(self, values: Iterable[object]) -> None:
        """Record every value of ``values``; validates each before counting it."""
        if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
            raise TypeError("values must be an iterable of numbers")
        for value in values:
            self.record(value)

    def buckets(self) -> tuple[HistogramBucket, ...]:
        """All buckets in order, including empty ones."""
        result: list[HistogramBucket] = []
        for index, count in enumerate(self._counts):
            lower = 0.0 if index == 0 else self._bounds[index - 1]
            upper = self._bounds[index] if index < len(self._bounds) else None
            result.append(HistogramBucket(lower=lower, upper=upper, count=count))
        return tuple(result)

    def percentile(self, p: object) -> float | None:
        """Return the value at percentile ``p`` (0-100), interpolated linearly.

        Returns ``None`` when the histogram is empty.  Ranks in the overflow
        bucket are reported at its lower edge, the largest finite bound.
        """
        pct = _as_finite_float(p, "p")
        if pct < 0.0 or pct > 100.0:
            raise ValueError(f"p must be within [0, 100], got {p!r}")
        total = self.total
        if total == 0:
            return None
        rank = pct / 100.0 * total
        cumulative = 0
        for index, count in enumerate(self._counts):
            if count == 0:
                continue
            if cumulative + count >= rank:
                lower = 0.0 if index == 0 else self._bounds[index - 1]
                if index == len(self._bounds):
                    return lower
                upper = self._bounds[index]
                fraction = (rank - cumulative) / count
                return lower + fraction * (upper - lower)
            cumulative += count
        # Unreachable for 0 <= p <= 100 because total > 0; kept for safety.
        return self._bounds[-1]

    def merge(self, other: object) -> FixedBucketHistogram:
        """Return a new histogram holding the counts of ``self`` plus ``other``.

        Both histograms must have identical bounds.  Neither operand changes.
        """
        if not isinstance(other, FixedBucketHistogram):
            raise TypeError(
                f"can only merge FixedBucketHistogram, not {type(other).__name__}"
            )
        if other._bounds != self._bounds:
            raise ValueError("cannot merge histograms with different bounds")
        merged = FixedBucketHistogram(self._bounds)
        merged._counts = [a + b for a, b in zip(self._counts, other._counts)]
        return merged

    def to_dict(self) -> dict[str, object]:
        """Export state with a fixed key order: bounds, counts, total."""
        return {
            "bounds": list(self._bounds),
            "counts": list(self._counts),
            "total": self.total,
        }

    def to_json(self) -> str:
        """Export :meth:`to_dict` as compact, key-sorted JSON."""
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FixedBucketHistogram):
            return NotImplemented
        return self._bounds == other._bounds and self._counts == other._counts

    __hash__ = None  # type: ignore[assignment]  # mutable, so unhashable

    def __repr__(self) -> str:
        return f"FixedBucketHistogram(bounds={self._bounds!r}, total={self.total})"
