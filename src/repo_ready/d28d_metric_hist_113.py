"""Deterministic fixed-bucket latency histogram (variant d28d-113).

:class:`LatencyHistogram` counts latency observations (in milliseconds) into
fixed buckets described by strictly increasing upper bounds.  Bucket ``i``
holds values in ``(bounds[i-1], bounds[i]]`` (the first bucket starts at 0),
and one extra overflow bucket holds values above the last bound.

Percentiles are estimated by linear interpolation inside the bucket that
contains the requested rank, then clamped to the exact observed minimum and
maximum.  Merging two histograms with identical bounds adds their counts.
Export via :meth:`LatencyHistogram.to_dict` / :meth:`LatencyHistogram.to_json`
is deterministic (sorted keys, fixed bucket order).

All inputs are validated strictly: booleans, non-numeric types, NaN, infinite
values, negative latencies and malformed bounds raise :class:`ValueError` or
:class:`TypeError` before any state changes.  Only the standard library is
used.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from collections.abc import Iterable
from typing import Any, Optional, Sequence

__all__ = [
    "DEFAULT_BOUNDS_MS",
    "LatencyHistogram",
    "merge_histograms",
]

#: Default upper bucket bounds in milliseconds.
DEFAULT_BOUNDS_MS: tuple[float, ...] = (
    1.0,
    2.0,
    5.0,
    10.0,
    20.0,
    50.0,
    100.0,
    200.0,
    500.0,
    1000.0,
    2000.0,
    5000.0,
    10000.0,
)


def _to_finite_float(value: Any, name: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-reals."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent as a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}")
    return number


def _validate_bounds(bounds: Any) -> tuple[float, ...]:
    if not isinstance(bounds, (list, tuple)):
        raise TypeError(f"bounds must be a list or tuple, got {type(bounds).__name__}")
    if len(bounds) == 0:
        raise ValueError("bounds must not be empty")
    result: list[float] = []
    for index, raw in enumerate(bounds):
        number = _to_finite_float(raw, f"bounds[{index}]")
        if number <= 0.0:
            raise ValueError(f"bounds[{index}] must be positive, got {number!r}")
        if result and number <= result[-1]:
            raise ValueError("bounds must be strictly increasing")
        result.append(number)
    return tuple(result)


def _validate_latency(value: Any) -> float:
    number = _to_finite_float(value, "latency")
    if number < 0.0:
        raise ValueError(f"latency must be non-negative, got {number!r}")
    return number


@dataclass
class LatencyHistogram:
    """Fixed-bucket latency histogram.

    ``bounds`` is the tuple of inclusive upper bounds in milliseconds; passing
    ``None`` selects :data:`DEFAULT_BOUNDS_MS`.  ``counts`` always has
    ``len(bounds) + 1`` entries, the last being the overflow bucket.
    """

    bounds: Optional[Sequence[float]] = None
    counts: list[int] = field(init=False)
    total: int = field(init=False, default=0)
    sum_ms: float = field(init=False, default=0.0)
    min_ms: Optional[float] = field(init=False, default=None)
    max_ms: Optional[float] = field(init=False, default=None)

    def __post_init__(self) -> None:
        raw = DEFAULT_BOUNDS_MS if self.bounds is None else self.bounds
        self.bounds = _validate_bounds(raw)
        self.counts = [0] * (len(self.bounds) + 1)

    # -- recording -------------------------------------------------------

    def _bucket_index(self, value: float) -> int:
        assert self.bounds is not None
        for index, bound in enumerate(self.bounds):
            if value <= bound:
                return index
        return len(self.bounds)

    def observe(self, value: Any) -> None:
        """Record one latency observation in milliseconds."""
        self.observe_all([value])

    def observe_all(self, values: Iterable[Any]) -> None:
        """Record several observations atomically.

        Every value is validated before any count changes, so a malformed
        value leaves the histogram untouched.
        """
        if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
            raise TypeError("values must be an iterable of latencies")
        validated = [_validate_latency(v) for v in values]
        if not validated:
            return
        new_sum = self.sum_ms
        for number in validated:
            new_sum += number
        if not math.isfinite(new_sum):
            raise ValueError("sum of latencies overflows to a non-finite value")
        for number in validated:
            self.counts[self._bucket_index(number)] += 1
            self.total += 1
            self.min_ms = number if self.min_ms is None else min(self.min_ms, number)
            self.max_ms = number if self.max_ms is None else max(self.max_ms, number)
        self.sum_ms = new_sum

    # -- queries ---------------------------------------------------------

    def percentile(self, p: Any) -> Optional[float]:
        """Estimate the ``p``-th percentile (0 <= p <= 100) in milliseconds.

        Returns ``None`` when the histogram is empty.
        """
        percent = _to_finite_float(p, "percentile")
        if not 0.0 <= percent <= 100.0:
            raise ValueError(f"percentile must be within [0, 100], got {percent!r}")
        if self.total == 0:
            return None
        assert self.bounds is not None and self.min_ms is not None and self.max_ms is not None
        rank = percent / 100.0 * self.total
        cumulative = 0
        for index, count in enumerate(self.counts):
            if count == 0:
                continue
            if cumulative + count >= rank:
                bucket_lower = 0.0 if index == 0 else self.bounds[index - 1]
                bucket_upper = self.bounds[index] if index < len(self.bounds) else self.max_ms
                # Tighten the bucket edges to the observed range; the bucket
                # is non-empty, so lower <= upper always holds here.
                lower = max(bucket_lower, self.min_ms)
                upper = min(bucket_upper, self.max_ms)
                fraction = min(max((rank - cumulative) / count, 0.0), 1.0)
                estimate = lower + fraction * (upper - lower)
                return min(max(estimate, self.min_ms), self.max_ms)
            cumulative += count
        return self.max_ms

    def mean(self) -> Optional[float]:
        """Exact mean of all observations, or ``None`` when empty."""
        if self.total == 0:
            return None
        return self.sum_ms / self.total

    # -- merge and export ------------------------------------------------

    def merge(self, other: Any) -> "LatencyHistogram":
        """Return a new histogram holding the combined observations.

        Both histograms must have identical bounds.  Neither input is changed.
        """
        if not isinstance(other, LatencyHistogram):
            raise TypeError(f"can only merge LatencyHistogram, got {type(other).__name__}")
        if self.bounds != other.bounds:
            raise ValueError("cannot merge histograms with different bounds")
        new_sum = self.sum_ms + other.sum_ms
        if not math.isfinite(new_sum):
            raise ValueError("sum of latencies overflows to a non-finite value")
        merged = LatencyHistogram(self.bounds)
        merged.counts = [a + b for a, b in zip(self.counts, other.counts)]
        merged.total = self.total + other.total
        merged.sum_ms = new_sum
        mins = [m for m in (self.min_ms, other.min_ms) if m is not None]
        maxs = [m for m in (self.max_ms, other.max_ms) if m is not None]
        merged.min_ms = min(mins) if mins else None
        merged.max_ms = max(maxs) if maxs else None
        return merged

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible snapshot of the histogram."""
        return {
            "bounds_ms": list(self.bounds or ()),
            "counts": list(self.counts),
            "total": self.total,
            "sum_ms": self.sum_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
        }

    def to_json(self) -> str:
        """Serialize :meth:`to_dict` as deterministic, sorted-key JSON."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def merge_histograms(histograms: Iterable[LatencyHistogram]) -> LatencyHistogram:
    """Merge several histograms with identical bounds into a new one.

    An empty iterable is an error because the bounds cannot be inferred.
    """
    if isinstance(histograms, (str, bytes)) or not isinstance(histograms, Iterable):
        raise TypeError("histograms must be an iterable of LatencyHistogram")
    items = list(histograms)
    if not items:
        raise ValueError("merge_histograms requires at least one histogram")
    result = items[0]
    if not isinstance(result, LatencyHistogram):
        raise TypeError(f"can only merge LatencyHistogram, got {type(result).__name__}")
    combined = LatencyHistogram(result.bounds)
    for item in items:
        combined = combined.merge(item)
    return combined
