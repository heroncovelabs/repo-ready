"""Deterministic fixed-bucket latency histogram (variant d28d-023).

A histogram is defined by strictly increasing, finite, non-negative upper
bucket bounds.  A sample ``v`` lands in the first bucket whose bound satisfies
``v <= bound`` (Prometheus ``le`` semantics); samples above the last bound land
in a trailing overflow bucket, so there is always ``len(bounds) + 1`` counts::

    hist = build_histogram([3.0, 12.0, 80.0], bounds=(10.0, 50.0, 100.0))
    percentile(hist, 50)          # linear interpolation inside a bucket
    merge_histograms(hist, hist)  # bounds must match exactly
    to_json(hist)                 # canonical, sorted-key JSON

Results never depend on sample order: counts are order-free and the running
sum uses ``math.fsum``.  Invalid input raises ``HistogramError``.
"""

from __future__ import annotations

import bisect
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

OVERFLOW_BOUND = "+Inf"


class HistogramError(ValueError):
    """Raised when histogram input is malformed."""


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_sample(value: object, what: str) -> float:
    if not _is_number(value):
        raise HistogramError(f"{what} must be a number")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise HistogramError(f"{what} must be finite")
    if number < 0:
        raise HistogramError(f"{what} must be non-negative")
    return number


def _check_bounds(bounds: Sequence[float]) -> tuple[float, ...]:
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence):
        raise HistogramError("bounds must be a sequence of numbers")
    if not bounds:
        raise HistogramError("bounds must not be empty")
    checked = tuple(_check_sample(bound, "bound") for bound in bounds)
    for lower, upper in zip(checked, checked[1:]):
        if upper <= lower:
            raise HistogramError("bounds must be strictly increasing")
    return checked


@dataclass(frozen=True)
class Histogram:
    """Immutable fixed-bucket histogram; ``counts[-1]`` is the overflow bucket."""

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    total: float
    minimum: float | None
    maximum: float | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bounds", _check_bounds(self.bounds))
        counts = tuple(self.counts)
        if len(counts) != len(self.bounds) + 1:
            raise HistogramError("counts must have len(bounds) + 1 entries")
        for count in counts:
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise HistogramError("counts must be non-negative integers")
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "total", _check_sample(self.total, "total"))
        if sum(counts) == 0:
            if self.minimum is not None or self.maximum is not None:
                raise HistogramError("empty histogram must not have min/max")
            if self.total != 0:
                raise HistogramError("empty histogram must have zero total")
            return
        if self.minimum is None or self.maximum is None:
            raise HistogramError("non-empty histogram requires min and max")
        minimum = _check_sample(self.minimum, "minimum")
        maximum = _check_sample(self.maximum, "maximum")
        if minimum > maximum:
            raise HistogramError("minimum must not exceed maximum")
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    @property
    def count(self) -> int:
        """Total number of recorded samples."""
        return sum(self.counts)


def build_histogram(samples: Iterable[float], bounds: Sequence[float]) -> Histogram:
    """Bucket ``samples`` into a histogram with the given upper ``bounds``."""
    checked_bounds = _check_bounds(bounds)
    if isinstance(samples, (str, bytes, Mapping)) or not isinstance(samples, Iterable):
        raise HistogramError("samples must be an iterable of numbers")
    values = [_check_sample(sample, "sample") for sample in samples]
    counts = [0] * (len(checked_bounds) + 1)
    for value in values:
        counts[bisect.bisect_left(checked_bounds, value)] += 1
    return Histogram(
        bounds=checked_bounds,
        counts=tuple(counts),
        total=math.fsum(values),
        minimum=min(values) if values else None,
        maximum=max(values) if values else None,
    )


def percentile(hist: Histogram, q: float) -> float | None:
    """Return the interpolated ``q``-th percentile (0..100), or None if empty.

    Within the selected bucket the value is linearly interpolated between the
    previous bound (0 for the first bucket) and the bucket's bound (the
    observed maximum for the overflow bucket), then clamped to [min, max].
    """
    if not _is_number(q) or not math.isfinite(q):
        raise HistogramError("percentile must be a finite number")
    if not 0 <= q <= 100:
        raise HistogramError("percentile must be between 0 and 100")
    count = hist.count
    if count == 0:
        return None
    assert hist.minimum is not None and hist.maximum is not None
    if q == 0:
        return hist.minimum
    if q == 100:
        return hist.maximum
    rank = q / 100 * count
    cumulative = 0
    for index, bucket_count in enumerate(hist.counts):
        if bucket_count and cumulative + bucket_count >= rank:
            lower = hist.bounds[index - 1] if index > 0 else 0.0
            upper = hist.bounds[index] if index < len(hist.bounds) else hist.maximum
            value = lower + (upper - lower) * (rank - cumulative) / bucket_count
            return min(max(value, hist.minimum), hist.maximum)
        cumulative += bucket_count
    return hist.maximum  # pragma: no cover - rank <= count always matches


def merge_histograms(*hists: Histogram) -> Histogram:
    """Combine histograms that share identical bounds."""
    if not hists:
        raise HistogramError("at least one histogram is required")
    for hist in hists:
        if not isinstance(hist, Histogram):
            raise HistogramError("only Histogram instances can be merged")
    bounds = hists[0].bounds
    if any(hist.bounds != bounds for hist in hists[1:]):
        raise HistogramError("cannot merge histograms with different bounds")
    filled = [hist for hist in hists if hist.count]
    return Histogram(
        bounds=bounds,
        counts=tuple(sum(column) for column in zip(*(hist.counts for hist in hists))),
        total=math.fsum(hist.total for hist in hists),
        minimum=min((hist.minimum for hist in filled), default=None),  # type: ignore[type-var]
        maximum=max((hist.maximum for hist in filled), default=None),  # type: ignore[type-var]
    )


def to_dict(hist: Histogram) -> dict[str, Any]:
    """Return a JSON-ready mapping; the overflow bucket's bound is ``"+Inf"``."""
    labels: list[float | str] = [*hist.bounds, OVERFLOW_BOUND]
    return {
        "buckets": [
            {"le": label, "count": count} for label, count in zip(labels, hist.counts)
        ],
        "count": hist.count,
        "max": hist.maximum,
        "min": hist.minimum,
        "sum": hist.total,
    }


def to_json(hist: Histogram) -> str:
    """Serialise ``hist`` as canonical JSON (sorted keys, compact separators)."""
    return json.dumps(to_dict(hist), sort_keys=True, separators=(",", ":"))


def from_dict(record: Mapping[str, Any]) -> Histogram:
    """Rebuild a histogram from ``to_dict`` output, validating every field."""
    if not isinstance(record, Mapping):
        raise HistogramError("record must be a mapping")
    buckets = record.get("buckets")
    if not isinstance(buckets, list) or len(buckets) < 2:
        raise HistogramError("record buckets must be a list of at least two entries")
    for bucket in buckets:
        if not isinstance(bucket, Mapping) or set(bucket) != {"le", "count"}:
            raise HistogramError("each bucket must have exactly 'le' and 'count'")
    if buckets[-1]["le"] != OVERFLOW_BOUND:
        raise HistogramError("last bucket must be the '+Inf' overflow bucket")
    hist = Histogram(
        bounds=tuple(bucket["le"] for bucket in buckets[:-1]),
        counts=tuple(bucket["count"] for bucket in buckets),
        total=record.get("sum"),  # type: ignore[arg-type]
        minimum=record.get("min"),
        maximum=record.get("max"),
    )
    if record.get("count") != hist.count:
        raise HistogramError("record count does not match bucket counts")
    return hist


def from_json(text: str) -> Histogram:
    """Parse ``to_json`` output back into a histogram."""
    if not isinstance(text, str):
        raise HistogramError("JSON input must be a string")
    try:
        record = json.loads(text)
    except json.JSONDecodeError as exc:
        raise HistogramError("invalid JSON") from exc
    return from_dict(record)
