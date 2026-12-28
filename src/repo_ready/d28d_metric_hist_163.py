"""Deterministic fixed-bucket latency histogram (variant d28d-163).

Pure standard library.  A :class:`LatencyHistogram` counts non-negative,
finite latency samples into buckets defined by strictly increasing upper
bounds.  A sample ``v`` lands in the first bucket whose bound satisfies
``v <= bound``; samples above the last bound go to a trailing overflow
bucket, so ``counts`` always has ``len(bounds) + 1`` entries.

- :func:`build_histogram` counts samples against the given bounds;
- :func:`percentile` estimates a percentile by linear interpolation inside
  the bucket holding the requested rank, clamped to the observed min/max;
- :func:`merge_histograms` adds histograms sharing identical bounds;
- :func:`histogram_to_json` / :func:`histogram_from_dict` export and
  re-import the histogram with strict validation of the record.

Every operation is a pure function of its inputs, and the JSON export uses
sorted keys and fixed separators, so output is byte-for-byte deterministic.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LatencyHistogram",
    "build_histogram",
    "histogram_from_dict",
    "histogram_to_dict",
    "histogram_to_json",
    "merge_histograms",
    "percentile",
]

_RECORD_KEYS = frozenset({"bounds", "counts", "count", "sum", "min", "max"})


@dataclass(frozen=True)
class LatencyHistogram:
    """Bucket counts plus summary statistics; ``min``/``max`` are ``None`` when empty."""

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    count: int
    sum: float
    min: float | None
    max: float | None


def _require_number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    if number < 0:
        raise ValueError(f"{what} must be non-negative, got {value!r}")
    return number


def _validate_bounds(bounds: Sequence[float]) -> tuple[float, ...]:
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence):
        raise TypeError("bounds must be a sequence of numbers")
    if not bounds:
        raise ValueError("bounds must not be empty")
    checked = tuple(_require_number(b, f"bounds[{i}]") for i, b in enumerate(bounds))
    if checked[0] <= 0:
        raise ValueError("bounds must be positive")
    for i in range(1, len(checked)):
        if checked[i] <= checked[i - 1]:
            raise ValueError("bounds must be strictly increasing")
    return checked


def _bucket_index(bounds: tuple[float, ...], value: float) -> int:
    for i, bound in enumerate(bounds):
        if value <= bound:
            return i
    return len(bounds)


def build_histogram(samples: Iterable[float], bounds: Sequence[float]) -> LatencyHistogram:
    """Count ``samples`` into buckets with the given upper ``bounds``."""
    checked_bounds = _validate_bounds(bounds)
    if isinstance(samples, (str, bytes)):
        raise TypeError("samples must be an iterable of numbers")
    counts = [0] * (len(checked_bounds) + 1)
    total = 0.0
    low: float | None = None
    high: float | None = None
    for i, sample in enumerate(samples):
        value = _require_number(sample, f"samples[{i}]")
        counts[_bucket_index(checked_bounds, value)] += 1
        total += value
        low = value if low is None else min(low, value)
        high = value if high is None else max(high, value)
    return LatencyHistogram(
        bounds=checked_bounds,
        counts=tuple(counts),
        count=sum(counts),
        sum=total,
        min=low,
        max=high,
    )


def percentile(hist: LatencyHistogram, q: float) -> float | None:
    """Estimate the ``q``-th percentile (0-100); ``None`` for an empty histogram."""
    if isinstance(q, bool) or not isinstance(q, (int, float)):
        raise TypeError(f"q must be a number, got {type(q).__name__}")
    if not 0 <= q <= 100:
        raise ValueError(f"q must be within [0, 100], got {q!r}")
    if hist.count == 0 or hist.min is None or hist.max is None:
        return None
    if q == 0:
        return hist.min
    rank = q / 100 * hist.count
    cumulative = 0
    for i, bucket_count in enumerate(hist.counts):
        if bucket_count == 0:
            continue
        if cumulative + bucket_count >= rank:
            lower = hist.bounds[i - 1] if i > 0 else 0.0
            upper = hist.bounds[i] if i < len(hist.bounds) else hist.max
            lower = max(lower, hist.min)
            upper = min(upper, hist.max)
            fraction = (rank - cumulative) / bucket_count
            return lower + (upper - lower) * fraction
        cumulative += bucket_count
    return hist.max


def merge_histograms(first: LatencyHistogram, *others: LatencyHistogram) -> LatencyHistogram:
    """Add histograms that share identical bounds into a new histogram."""
    hists = (first, *others)
    for hist in hists:
        if not isinstance(hist, LatencyHistogram):
            raise TypeError(f"cannot merge {type(hist).__name__}")
        if hist.bounds != first.bounds:
            raise ValueError("cannot merge histograms with different bounds")
    counts = tuple(sum(column) for column in zip(*(h.counts for h in hists)))
    mins = [h.min for h in hists if h.min is not None]
    maxes = [h.max for h in hists if h.max is not None]
    return LatencyHistogram(
        bounds=first.bounds,
        counts=counts,
        count=sum(counts),
        sum=math.fsum(h.sum for h in hists),
        min=min(mins) if mins else None,
        max=max(maxes) if maxes else None,
    )


def histogram_to_dict(hist: LatencyHistogram) -> dict[str, Any]:
    """Return a JSON-ready mapping of ``hist``."""
    return {
        "bounds": list(hist.bounds),
        "counts": list(hist.counts),
        "count": hist.count,
        "sum": hist.sum,
        "min": hist.min,
        "max": hist.max,
    }


def histogram_to_json(hist: LatencyHistogram) -> str:
    """Serialise ``hist`` as compact JSON with sorted keys."""
    return json.dumps(histogram_to_dict(hist), sort_keys=True, separators=(",", ":"))


def histogram_from_dict(record: Mapping[str, Any]) -> LatencyHistogram:
    """Rebuild a histogram from an exported record, rejecting malformed input."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(str(k) for k in keys - _RECORD_KEYS)
        raise ValueError(f"record keys mismatch: missing={missing} extra={extra}")
    bounds = _validate_bounds(record["bounds"])
    raw_counts = record["counts"]
    if not isinstance(raw_counts, list) or len(raw_counts) != len(bounds) + 1:
        raise ValueError("counts must be a list with len(bounds) + 1 entries")
    for i, c in enumerate(raw_counts):
        if isinstance(c, bool) or not isinstance(c, int) or c < 0:
            raise ValueError(f"counts[{i}] must be a non-negative integer")
    counts = tuple(raw_counts)
    count = record["count"]
    if isinstance(count, bool) or not isinstance(count, int) or count != sum(counts):
        raise ValueError("count must equal the sum of counts")
    total = _require_number(record["sum"], "sum")
    if count == 0:
        if record["min"] is not None or record["max"] is not None or total != 0:
            raise ValueError("empty histogram must have sum 0 and null min/max")
        low = high = None
    else:
        low = _require_number(record["min"], "min")
        high = _require_number(record["max"], "max")
        if low > high:
            raise ValueError("min must not exceed max")
    return LatencyHistogram(
        bounds=bounds, counts=counts, count=count, sum=total, min=low, max=high
    )
