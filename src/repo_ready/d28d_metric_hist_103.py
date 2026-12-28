"""Deterministic fixed-bucket latency histogram (metric_hist, variant d28d-103).

A histogram is defined by strictly increasing, finite, non-negative bucket
upper bounds. A sample ``v`` falls into the first bucket whose bound satisfies
``v <= bound``; samples above the last bound land in a trailing overflow
bucket. Histograms are immutable, can be merged when their bounds match, and
export to a canonical JSON document (sorted keys, compact separators) that can
be parsed back with strict validation.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "HistogramError",
    "LatencyHistogram",
    "build_histogram",
    "histogram_from_dict",
    "histogram_from_json",
    "histogram_to_dict",
    "histogram_to_json",
    "merge_histograms",
    "percentile",
]


class HistogramError(ValueError):
    """Raised for invalid bounds, samples, records, or operations."""


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_latency(value: object, what: str) -> float:
    if not _is_number(value):
        raise HistogramError(f"{what} must be a number, got {type(value).__name__}")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise HistogramError(f"{what} must be finite, got {value!r}")
    if number < 0:
        raise HistogramError(f"{what} must be non-negative, got {value!r}")
    return number


def _validate_bounds(bounds: Sequence[object]) -> tuple[float, ...]:
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence):
        raise HistogramError("bounds must be a sequence of numbers")
    if not bounds:
        raise HistogramError("bounds must contain at least one value")
    result = tuple(_validate_latency(b, f"bounds[{i}]") for i, b in enumerate(bounds))
    for i in range(1, len(result)):
        if result[i] <= result[i - 1]:
            raise HistogramError(
                f"bounds must be strictly increasing: bounds[{i}]={result[i]!r} "
                f"<= bounds[{i - 1}]={result[i - 1]!r}"
            )
    return result


@dataclass(frozen=True)
class LatencyHistogram:
    """Immutable fixed-bucket histogram.

    ``counts`` has ``len(bounds) + 1`` entries; the last one is the overflow
    bucket. ``minimum``/``maximum`` are ``None`` exactly when ``count == 0``.
    """

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    total: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if _validate_bounds(self.bounds) != self.bounds:
            raise HistogramError("bounds must be a tuple of floats")
        if not isinstance(self.counts, tuple) or len(self.counts) != len(self.bounds) + 1:
            raise HistogramError(
                f"counts must be a tuple of length {len(self.bounds) + 1}"
            )
        for i, c in enumerate(self.counts):
            if not isinstance(c, int) or isinstance(c, bool) or c < 0:
                raise HistogramError(f"counts[{i}] must be a non-negative integer")
        _validate_latency(self.total, "total")
        if self.count == 0:
            if self.minimum is not None or self.maximum is not None or self.total != 0:
                raise HistogramError("empty histogram must have total 0 and no min/max")
            return
        if self.minimum is None or self.maximum is None:
            raise HistogramError("non-empty histogram requires minimum and maximum")
        lo = _validate_latency(self.minimum, "minimum")
        hi = _validate_latency(self.maximum, "maximum")
        if lo > hi:
            raise HistogramError("minimum must not exceed maximum")
        if self.counts[_bucket_index(self.bounds, lo)] == 0:
            raise HistogramError("minimum falls in an empty bucket")
        if self.counts[_bucket_index(self.bounds, hi)] == 0:
            raise HistogramError("maximum falls in an empty bucket")

    @property
    def count(self) -> int:
        """Total number of recorded samples."""
        return sum(self.counts)


def _bucket_index(bounds: tuple[float, ...], value: float) -> int:
    return bisect_left(bounds, value)


def build_histogram(
    bounds: Sequence[float], samples: Iterable[float] = ()
) -> LatencyHistogram:
    """Build a histogram over ``bounds`` from ``samples`` (may be empty)."""
    edges = _validate_bounds(bounds)
    counts = [0] * (len(edges) + 1)
    values: list[float] = []
    for i, sample in enumerate(samples):
        value = _validate_latency(sample, f"samples[{i}]")
        counts[_bucket_index(edges, value)] += 1
        values.append(value)
    if not values:
        return LatencyHistogram(bounds=edges, counts=tuple(counts))
    return LatencyHistogram(
        bounds=edges,
        counts=tuple(counts),
        total=math.fsum(values),
        minimum=min(values),
        maximum=max(values),
    )


def merge_histograms(first: LatencyHistogram, second: LatencyHistogram) -> LatencyHistogram:
    """Combine two histograms that share identical bounds."""
    if first.bounds != second.bounds:
        raise HistogramError("cannot merge histograms with different bounds")
    counts = tuple(a + b for a, b in zip(first.counts, second.counts))
    present = [h for h in (first, second) if h.count]
    if not present:
        return LatencyHistogram(bounds=first.bounds, counts=counts)
    return LatencyHistogram(
        bounds=first.bounds,
        counts=counts,
        total=math.fsum(h.total for h in present),
        minimum=min(h.minimum for h in present),  # type: ignore[type-var]
        maximum=max(h.maximum for h in present),  # type: ignore[type-var]
    )


def percentile(histogram: LatencyHistogram, q: float) -> float:
    """Estimate the ``q``-th percentile (0..100) by linear interpolation.

    The rank ``q / 100 * count`` is located in its bucket and interpolated
    between the bucket's edges, clamped to the observed minimum and maximum.
    """
    if not _is_number(q) or not math.isfinite(q) or not 0 <= q <= 100:
        raise HistogramError(f"q must be a number in [0, 100], got {q!r}")
    if histogram.count == 0:
        raise HistogramError("percentile is undefined for an empty histogram")
    lo_seen = histogram.minimum
    hi_seen = histogram.maximum
    assert lo_seen is not None and hi_seen is not None
    if q == 0:
        return lo_seen
    if q == 100:
        return hi_seen
    rank = q / 100 * histogram.count
    cumulative = 0
    for i, bucket_count in enumerate(histogram.counts):
        if bucket_count == 0:
            continue
        if cumulative + bucket_count >= rank:
            lower = histogram.bounds[i - 1] if i > 0 else 0.0
            upper = histogram.bounds[i] if i < len(histogram.bounds) else hi_seen
            lower = max(lower, lo_seen)
            upper = min(upper, hi_seen)
            fraction = (rank - cumulative) / bucket_count
            return lower + (upper - lower) * fraction
        cumulative += bucket_count
    return hi_seen  # pragma: no cover - unreachable for valid histograms


def histogram_to_dict(histogram: LatencyHistogram) -> dict[str, Any]:
    """Return a plain, JSON-compatible representation of ``histogram``."""
    return {
        "bounds": list(histogram.bounds),
        "count": histogram.count,
        "counts": list(histogram.counts),
        "max": histogram.maximum,
        "min": histogram.minimum,
        "sum": histogram.total,
        "variant": "d28d-103",
    }


def histogram_to_json(histogram: LatencyHistogram) -> str:
    """Serialize ``histogram`` to canonical JSON (sorted keys, compact)."""
    return json.dumps(
        histogram_to_dict(histogram), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


_RECORD_KEYS = frozenset({"bounds", "count", "counts", "max", "min", "sum", "variant"})


def histogram_from_dict(record: Mapping[str, Any]) -> LatencyHistogram:
    """Rebuild a histogram from :func:`histogram_to_dict` output, strictly."""
    if not isinstance(record, Mapping):
        raise HistogramError("record must be a mapping")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(str(k) for k in keys - _RECORD_KEYS)
        raise HistogramError(f"malformed record: missing={missing} extra={extra}")
    if record["variant"] != "d28d-103":
        raise HistogramError(f"unsupported variant {record['variant']!r}")
    bounds = record["bounds"]
    counts = record["counts"]
    if not isinstance(bounds, list) or not isinstance(counts, list):
        raise HistogramError("bounds and counts must be lists")
    histogram = LatencyHistogram(
        bounds=_validate_bounds(bounds),
        counts=tuple(counts),
        total=record["sum"],
        minimum=record["min"],
        maximum=record["max"],
    )
    if type(record["count"]) is not int or record["count"] != histogram.count:
        raise HistogramError("count does not match the sum of counts")
    return histogram


def histogram_from_json(text: str) -> LatencyHistogram:
    """Parse a histogram from :func:`histogram_to_json` output."""
    if not isinstance(text, str):
        raise HistogramError("JSON input must be a string")
    try:
        record = json.loads(text)
    except json.JSONDecodeError as exc:
        raise HistogramError(f"invalid JSON: {exc.msg}") from exc
    return histogram_from_dict(record)
