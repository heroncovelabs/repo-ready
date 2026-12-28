"""Deterministic fixed-bucket latency histogram (variant d28d-083).

Pure standard library.  A :class:`LatencyHistogram` counts non-negative
latency samples into buckets defined by strictly increasing, finite, positive
upper bounds.  Bucket ``i`` holds samples ``v`` with
``bounds[i - 1] < v <= bounds[i]`` (the first bucket starts at ``0``); one
extra overflow bucket holds samples above the last bound.

- :func:`build_histogram` counts samples into a new histogram;
- :func:`percentile` estimates a percentile by linear interpolation inside
  the bucket holding the requested rank, with bucket edges clamped to the
  observed minimum and maximum;
- :func:`merge_histograms` adds histograms that share the same bounds;
- :func:`histogram_to_json` and :func:`histogram_from_dict` export and
  re-import a histogram as a JSON document with sorted keys.

Sums use :func:`math.fsum` so results do not depend on sample order.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_PERCENTILES",
    "LatencyHistogram",
    "build_histogram",
    "histogram_from_dict",
    "histogram_to_json",
    "merge_histograms",
    "percentile",
]

#: Percentiles included in :func:`histogram_to_json` by default.
DEFAULT_PERCENTILES = (50.0, 90.0, 99.0)

_FIELDS = frozenset({"bounds", "counts", "count", "sum", "min", "max", "percentiles"})


@dataclass(frozen=True)
class LatencyHistogram:
    """Bucket counts plus summary statistics; ``min``/``max`` are ``None`` when empty."""

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    count: int
    sum: float
    min: float | None
    max: float | None

    def __post_init__(self) -> None:
        _validate_bounds(self.bounds)
        if len(self.counts) != len(self.bounds) + 1:
            raise ValueError("counts must have one entry per bound plus an overflow bucket")
        for value in self.counts:
            if not _is_int(value) or value < 0:
                raise ValueError(f"bucket counts must be non-negative integers, got {value!r}")
        if not _is_int(self.count) or self.count != sum(self.counts):
            raise ValueError("count must equal the sum of bucket counts")
        _require_latency(self.sum, "sum")
        if self.count == 0:
            if self.min is not None or self.max is not None or self.sum != 0:
                raise ValueError("an empty histogram must have sum 0 and no min/max")
            return
        if self.min is None or self.max is None:
            raise ValueError("a non-empty histogram needs min and max")
        _require_latency(self.min, "min")
        _require_latency(self.max, "max")
        if self.min > self.max:
            raise ValueError("min must not exceed max")
        if _bucket_index(self.bounds, self.min) != _first_nonempty(self.counts):
            raise ValueError("min does not fall in the first non-empty bucket")
        if _bucket_index(self.bounds, self.max) != _last_nonempty(self.counts):
            raise ValueError("max does not fall in the last non-empty bucket")


def build_histogram(samples: Iterable[float], bounds: Sequence[float]) -> LatencyHistogram:
    """Count ``samples`` (non-negative finite numbers) into buckets with upper ``bounds``."""
    edges = _coerce_bounds(bounds)
    counts = [0] * (len(edges) + 1)
    values: list[float] = []
    for sample in samples:
        value = _require_latency(sample, "sample")
        counts[_bucket_index(edges, value)] += 1
        values.append(value)
    return LatencyHistogram(
        bounds=edges,
        counts=tuple(counts),
        count=len(values),
        sum=math.fsum(values),
        min=min(values) if values else None,
        max=max(values) if values else None,
    )


def percentile(hist: LatencyHistogram, q: float) -> float | None:
    """Estimate the ``q``-th percentile (``0 <= q <= 100``); ``None`` when empty."""
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 <= q <= 100:
        raise ValueError(f"percentile must be a number in [0, 100], got {q!r}")
    if hist.count == 0:
        return None
    assert hist.min is not None and hist.max is not None
    if q == 0:
        return hist.min
    rank = q / 100 * hist.count
    cumulative = 0
    for index, bucket_count in enumerate(hist.counts):
        if bucket_count == 0:
            continue
        if cumulative + bucket_count >= rank:
            lower = hist.bounds[index - 1] if index > 0 else 0.0
            upper = hist.bounds[index] if index < len(hist.bounds) else hist.max
            lower = max(lower, hist.min)
            upper = min(upper, hist.max)
            fraction = (rank - cumulative) / bucket_count
            return lower + (upper - lower) * fraction
        cumulative += bucket_count
    return hist.max


def merge_histograms(*hists: LatencyHistogram) -> LatencyHistogram:
    """Add histograms that share identical bounds; at least one is required."""
    if not hists:
        raise ValueError("merge_histograms needs at least one histogram")
    for hist in hists:
        if not isinstance(hist, LatencyHistogram):
            raise TypeError(f"expected LatencyHistogram, got {type(hist).__name__}")
    bounds = hists[0].bounds
    if any(hist.bounds != bounds for hist in hists[1:]):
        raise ValueError("cannot merge histograms with different bounds")
    filled = [hist for hist in hists if hist.count]
    return LatencyHistogram(
        bounds=bounds,
        counts=tuple(sum(column) for column in zip(*(hist.counts for hist in hists))),
        count=sum(hist.count for hist in hists),
        sum=math.fsum(hist.sum for hist in hists),
        min=min(hist.min for hist in filled) if filled else None,  # type: ignore[type-var]
        max=max(hist.max for hist in filled) if filled else None,  # type: ignore[type-var]
    )


def histogram_to_json(
    hist: LatencyHistogram, percentiles: Sequence[float] = DEFAULT_PERCENTILES
) -> str:
    """Serialise ``hist`` with estimated ``percentiles`` as sorted-key JSON."""
    estimates = {f"p{q:g}": percentile(hist, q) for q in percentiles}
    document = {
        "bounds": list(hist.bounds),
        "counts": list(hist.counts),
        "count": hist.count,
        "sum": hist.sum,
        "min": hist.min,
        "max": hist.max,
        "percentiles": estimates,
    }
    return json.dumps(document, sort_keys=True, allow_nan=False)


def histogram_from_dict(record: Mapping[str, object]) -> LatencyHistogram:
    """Rebuild a histogram from a decoded :func:`histogram_to_json` document.

    The ``percentiles`` entry is optional and ignored; unknown keys are rejected.
    """
    if not isinstance(record, Mapping):
        raise ValueError(f"histogram record must be a mapping, got {type(record).__name__}")
    unknown = sorted(set(record) - _FIELDS)
    if unknown:
        raise ValueError(f"unknown histogram fields: {', '.join(map(str, unknown))}")
    missing = sorted(_FIELDS - {"percentiles"} - set(record))
    if missing:
        raise ValueError(f"missing histogram fields: {', '.join(missing)}")
    bounds, counts = record["bounds"], record["counts"]
    if not isinstance(bounds, list) or not isinstance(counts, list):
        raise ValueError("bounds and counts must be lists")
    return LatencyHistogram(
        bounds=_coerce_bounds(bounds),
        counts=tuple(counts),
        count=record["count"],  # type: ignore[arg-type]
        sum=_require_latency(record["sum"], "sum"),
        min=None if record["min"] is None else _require_latency(record["min"], "min"),
        max=None if record["max"] is None else _require_latency(record["max"], "max"),
    )


def _coerce_bounds(bounds: Sequence[float]) -> tuple[float, ...]:
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence):
        raise ValueError("bounds must be a sequence of numbers")
    edges = tuple(_require_number(bound, "bound") for bound in bounds)
    _validate_bounds(edges)
    return edges


def _validate_bounds(bounds: tuple[float, ...]) -> None:
    if not isinstance(bounds, tuple) or not bounds:
        raise ValueError("bounds must be a non-empty tuple")
    previous = 0.0
    for bound in bounds:
        _require_number(bound, "bound")
        if bound <= previous:
            raise ValueError("bounds must be positive and strictly increasing")
        previous = bound


def _require_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return float(value)


def _require_latency(value: object, label: str) -> float:
    number = _require_number(value, label)
    if number < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return number


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _bucket_index(bounds: tuple[float, ...], value: float) -> int:
    return bisect_left(bounds, value)


def _first_nonempty(counts: tuple[int, ...]) -> int:
    return next(index for index, value in enumerate(counts) if value)


def _last_nonempty(counts: tuple[int, ...]) -> int:
    return max(index for index, value in enumerate(counts) if value)
