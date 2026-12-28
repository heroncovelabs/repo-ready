"""Deterministic fixed-bucket latency histogram (variant d28d-043).

Pure standard library.  A :class:`LatencyHistogram` counts non-negative
latency samples into buckets defined by strictly increasing upper bounds:

- a sample ``v`` lands in the first bucket whose bound satisfies ``v <= bound``;
- samples above the last bound land in a final overflow bucket.

:func:`build_histogram` creates a histogram from samples,
:func:`merge_histograms` combines histograms sharing the same bounds,
:func:`percentile` estimates a percentile by linear interpolation inside the
bucket holding the requested rank, and :func:`histogram_to_json` /
:func:`histogram_from_dict` export and re-import a stable JSON form.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "OVERFLOW_BOUND",
    "LatencyHistogram",
    "build_histogram",
    "histogram_from_dict",
    "histogram_to_dict",
    "histogram_to_json",
    "merge_histograms",
    "percentile",
]

#: Upper bound label of the overflow bucket in the exported form.
OVERFLOW_BOUND = "+Inf"


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_sample(value: object) -> float:
    if not _is_real(value) or not math.isfinite(value) or value < 0:  # type: ignore[arg-type]
        raise ValueError(f"latency sample must be a finite non-negative number, got {value!r}")
    return float(value)  # type: ignore[arg-type]


def _validate_bounds(bounds: Iterable[object]) -> tuple[float, ...]:
    if isinstance(bounds, (str, bytes)):
        raise ValueError("bounds must be a sequence of numbers")
    result = tuple(_validate_sample(bound) for bound in bounds)
    if not result:
        raise ValueError("bounds must contain at least one upper bound")
    if any(later <= earlier for earlier, later in zip(result, result[1:])):
        raise ValueError(f"bounds must be strictly increasing, got {list(result)!r}")
    return result


@dataclass(frozen=True)
class LatencyHistogram:
    """Bucket counts plus summary statistics of the recorded samples.

    ``counts`` has one entry per bound followed by the overflow bucket.
    ``minimum`` and ``maximum`` are ``None`` exactly when ``count`` is zero.
    """

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    count: int
    total: float
    minimum: float | None
    maximum: float | None

    def __post_init__(self) -> None:
        bounds = _validate_bounds(self.bounds)
        if bounds != self.bounds:
            raise ValueError("bounds must be a tuple of floats")
        if not isinstance(self.counts, tuple) or len(self.counts) != len(bounds) + 1:
            raise ValueError(f"counts must be a tuple of {len(bounds) + 1} bucket counts")
        for bucket_count in self.counts:
            if not isinstance(bucket_count, int) or isinstance(bucket_count, bool) or bucket_count < 0:
                raise ValueError(f"bucket counts must be non-negative integers, got {bucket_count!r}")
        if not isinstance(self.count, int) or isinstance(self.count, bool) or self.count != sum(self.counts):
            raise ValueError("count must equal the sum of bucket counts")
        _validate_sample(self.total)
        if self.count == 0:
            if self.minimum is not None or self.maximum is not None or self.total != 0:
                raise ValueError("an empty histogram must have no minimum, maximum or total")
            return
        if self.minimum is None or self.maximum is None:
            raise ValueError("a non-empty histogram needs a minimum and maximum")
        if not _validate_sample(self.minimum) <= _validate_sample(self.maximum):
            raise ValueError("minimum must not exceed maximum")
        if self.counts[_bucket_index(bounds, self.minimum)] == 0:
            raise ValueError("minimum falls in an empty bucket")
        if self.counts[_bucket_index(bounds, self.maximum)] == 0:
            raise ValueError("maximum falls in an empty bucket")

    @property
    def mean(self) -> float | None:
        """Arithmetic mean of the samples, or ``None`` when empty."""
        return self.total / self.count if self.count else None


def _bucket_index(bounds: tuple[float, ...], value: float) -> int:
    return bisect_left(bounds, value)


def build_histogram(samples: Iterable[object], bounds: Iterable[object]) -> LatencyHistogram:
    """Count ``samples`` into the buckets defined by ``bounds``.

    Raises :class:`ValueError` for invalid bounds or any sample that is not a
    finite non-negative number (booleans are rejected).
    """
    checked_bounds = _validate_bounds(bounds)
    values = [_validate_sample(sample) for sample in samples]
    counts = [0] * (len(checked_bounds) + 1)
    for value in values:
        counts[_bucket_index(checked_bounds, value)] += 1
    return LatencyHistogram(
        bounds=checked_bounds,
        counts=tuple(counts),
        count=len(values),
        total=math.fsum(values),
        minimum=min(values) if values else None,
        maximum=max(values) if values else None,
    )


def merge_histograms(first: LatencyHistogram, *others: LatencyHistogram) -> LatencyHistogram:
    """Combine histograms that share identical bounds into one."""
    histograms = (first, *others)
    for histogram in histograms:
        if not isinstance(histogram, LatencyHistogram):
            raise TypeError(f"expected LatencyHistogram, got {type(histogram).__name__}")
        if histogram.bounds != first.bounds:
            raise ValueError("cannot merge histograms with different bounds")
    minimums = [h.minimum for h in histograms if h.minimum is not None]
    maximums = [h.maximum for h in histograms if h.maximum is not None]
    return LatencyHistogram(
        bounds=first.bounds,
        counts=tuple(sum(column) for column in zip(*(h.counts for h in histograms))),
        count=sum(h.count for h in histograms),
        total=math.fsum(h.total for h in histograms),
        minimum=min(minimums) if minimums else None,
        maximum=max(maximums) if maximums else None,
    )


def percentile(histogram: LatencyHistogram, q: float) -> float | None:
    """Estimate the ``q``-th percentile (``0 <= q <= 100``) of ``histogram``.

    The rank ``q / 100 * count`` is located in its bucket and interpolated
    linearly between the bucket's lower and upper edges.  The first bucket
    starts at ``0`` and the overflow bucket ends at the observed maximum; the
    estimate is clamped to ``[minimum, maximum]``.  Returns ``None`` for an
    empty histogram.
    """
    if not _is_real(q) or not 0 <= q <= 100:
        raise ValueError(f"percentile must be a number between 0 and 100, got {q!r}")
    if histogram.count == 0:
        return None
    assert histogram.minimum is not None and histogram.maximum is not None
    rank = q / 100 * histogram.count
    cumulative = 0
    for index, bucket_count in enumerate(histogram.counts):
        if bucket_count and cumulative + bucket_count >= rank:
            lower = histogram.bounds[index - 1] if index else 0.0
            upper = histogram.bounds[index] if index < len(histogram.bounds) else histogram.maximum
            estimate = lower + (rank - cumulative) / bucket_count * (upper - lower)
            return min(max(estimate, histogram.minimum), histogram.maximum)
        cumulative += bucket_count
    return histogram.maximum


def histogram_to_dict(histogram: LatencyHistogram) -> dict[str, Any]:
    """Return a JSON-compatible mapping; the overflow bound is ``"+Inf"``."""
    labels: list[float | str] = [*histogram.bounds, OVERFLOW_BOUND]
    return {
        "buckets": [{"le": le, "count": n} for le, n in zip(labels, histogram.counts)],
        "count": histogram.count,
        "max": histogram.maximum,
        "min": histogram.minimum,
        "sum": histogram.total,
    }


def histogram_to_json(histogram: LatencyHistogram) -> str:
    """Serialise ``histogram`` to compact JSON with sorted keys."""
    return json.dumps(histogram_to_dict(histogram), sort_keys=True, separators=(",", ":"))


def histogram_from_dict(record: Mapping[str, Any]) -> LatencyHistogram:
    """Rebuild a histogram from :func:`histogram_to_dict` output.

    Raises :class:`ValueError` for malformed or inconsistent records.
    """
    if not isinstance(record, Mapping):
        raise ValueError("histogram record must be a mapping")
    buckets = record.get("buckets")
    if not isinstance(buckets, list) or len(buckets) < 2:
        raise ValueError("record needs a 'buckets' list with at least two entries")
    for bucket in buckets:
        if not isinstance(bucket, Mapping) or set(bucket) != {"le", "count"}:
            raise ValueError(f"malformed bucket entry: {bucket!r}")
    if buckets[-1]["le"] != OVERFLOW_BOUND:
        raise ValueError(f"last bucket must have le={OVERFLOW_BOUND!r}")
    minimum = record.get("min")
    maximum = record.get("max")
    return LatencyHistogram(
        bounds=_validate_bounds(bucket["le"] for bucket in buckets[:-1]),
        counts=tuple(bucket["count"] for bucket in buckets),
        count=record.get("count"),  # type: ignore[arg-type]
        total=_validate_sample(record.get("sum")),
        minimum=None if minimum is None else _validate_sample(minimum),
        maximum=None if maximum is None else _validate_sample(maximum),
    )
