"""Deterministic fixed-bucket latency histogram (metric_hist, variant d28d-073).

A histogram is defined by strictly increasing, finite, non-negative upper
bucket bounds.  Bucket ``i`` counts samples ``v`` with
``bounds[i - 1] < v <= bounds[i]`` (the first bucket starts at zero) and one
extra overflow bucket counts samples above the last bound.

``build_histogram`` buckets raw latency samples, ``percentile`` estimates a
percentile by linear interpolation inside the bucket holding the requested
rank (clamped to the observed minimum and maximum), ``merge_histograms``
combines histograms sharing the same bounds, and ``to_json`` /
``histogram_from_dict`` round-trip a histogram through a canonical JSON
record.  Every input is validated strictly and identical input always yields
identical output.  Only the standard library is used.
"""

from __future__ import annotations

import bisect
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LatencyHistogram",
    "build_histogram",
    "histogram_from_dict",
    "merge_histograms",
    "percentile",
    "to_dict",
    "to_json",
]

_RECORD_KEYS = frozenset({"bounds", "counts", "count", "total", "min", "max"})


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_latency(value: object, what: str) -> float:
    if not _is_real(value):
        raise ValueError(f"{what} must be a real number, got {value!r}")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{what} must be finite and non-negative, got {value!r}")
    return number


def _check_bounds(bounds: Iterable[object]) -> tuple[float, ...]:
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Iterable):
        raise ValueError("bounds must be a sequence of numbers")
    checked = tuple(_check_latency(bound, "bucket bound") for bound in bounds)
    if not checked:
        raise ValueError("bounds must contain at least one bucket bound")
    for previous, current in zip(checked, checked[1:]):
        if current <= previous:
            raise ValueError("bounds must be strictly increasing")
    return checked


@dataclass(frozen=True)
class LatencyHistogram:
    """Immutable fixed-bucket histogram; ``counts`` has one overflow slot."""

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    count: int
    total: float
    minimum: float | None
    maximum: float | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bounds", _check_bounds(self.bounds))
        counts = tuple(self.counts)
        if len(counts) != len(self.bounds) + 1:
            raise ValueError("counts must have exactly one entry per bound plus overflow")
        for value in counts:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"bucket counts must be non-negative integers, got {value!r}")
        object.__setattr__(self, "counts", counts)
        if not isinstance(self.count, int) or isinstance(self.count, bool):
            raise ValueError(f"count must be an integer, got {self.count!r}")
        if self.count != sum(counts):
            raise ValueError("count must equal the sum of bucket counts")
        object.__setattr__(self, "total", _check_latency(self.total, "total"))
        if self.count == 0:
            if self.minimum is not None or self.maximum is not None or self.total != 0:
                raise ValueError("an empty histogram must have no minimum, maximum or total")
            return
        if self.minimum is None or self.maximum is None:
            raise ValueError("a non-empty histogram requires minimum and maximum")
        minimum = _check_latency(self.minimum, "minimum")
        maximum = _check_latency(self.maximum, "maximum")
        if minimum > maximum:
            raise ValueError("minimum must not exceed maximum")
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    @property
    def mean(self) -> float | None:
        """Arithmetic mean of the samples, or ``None`` when empty."""
        return None if self.count == 0 else self.total / self.count


def build_histogram(samples: Iterable[object], bounds: Iterable[object]) -> LatencyHistogram:
    """Bucket latency ``samples`` into the fixed buckets given by ``bounds``."""
    checked_bounds = _check_bounds(bounds)
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Iterable):
        raise ValueError("samples must be an iterable of numbers")
    values = [_check_latency(sample, "sample") for sample in samples]
    counts = [0] * (len(checked_bounds) + 1)
    for value in values:
        counts[bisect.bisect_left(checked_bounds, value)] += 1
    return LatencyHistogram(
        bounds=checked_bounds,
        counts=tuple(counts),
        count=len(values),
        total=math.fsum(values),
        minimum=min(values) if values else None,
        maximum=max(values) if values else None,
    )


def percentile(histogram: LatencyHistogram, q: float) -> float | None:
    """Estimate the ``q``-th percentile (0-100); ``None`` for an empty histogram."""
    if not isinstance(histogram, LatencyHistogram):
        raise ValueError("histogram must be a LatencyHistogram")
    if not _is_real(q) or not 0 <= q <= 100:
        raise ValueError(f"q must be a number between 0 and 100, got {q!r}")
    if histogram.count == 0:
        return None
    assert histogram.minimum is not None and histogram.maximum is not None
    rank = q / 100 * histogram.count
    if rank <= 0:
        return histogram.minimum
    before = 0
    for index, bucket_count in enumerate(histogram.counts):
        if bucket_count and before + bucket_count >= rank:
            lower = histogram.minimum
            if index > 0:
                lower = max(lower, histogram.bounds[index - 1])
            upper = histogram.maximum
            if index < len(histogram.bounds):
                upper = min(upper, histogram.bounds[index])
            return lower + (upper - lower) * (rank - before) / bucket_count
        before += bucket_count
    return histogram.maximum


def merge_histograms(*histograms: LatencyHistogram) -> LatencyHistogram:
    """Combine histograms that share identical bounds into a new histogram."""
    if not histograms:
        raise ValueError("at least one histogram is required")
    for histogram in histograms:
        if not isinstance(histogram, LatencyHistogram):
            raise ValueError("only LatencyHistogram instances can be merged")
    bounds = histograms[0].bounds
    if any(histogram.bounds != bounds for histogram in histograms):
        raise ValueError("histograms must share identical bounds to be merged")
    filled = [histogram for histogram in histograms if histogram.count]
    return LatencyHistogram(
        bounds=bounds,
        counts=tuple(sum(column) for column in zip(*(h.counts for h in histograms))),
        count=sum(histogram.count for histogram in histograms),
        total=math.fsum(histogram.total for histogram in histograms),
        minimum=min((h.minimum for h in filled), default=None),  # type: ignore[type-var]
        maximum=max((h.maximum for h in filled), default=None),  # type: ignore[type-var]
    )


def to_dict(histogram: LatencyHistogram) -> dict[str, Any]:
    """Return the JSON-ready record for ``histogram``."""
    if not isinstance(histogram, LatencyHistogram):
        raise ValueError("histogram must be a LatencyHistogram")
    return {
        "bounds": list(histogram.bounds),
        "counts": list(histogram.counts),
        "count": histogram.count,
        "total": histogram.total,
        "min": histogram.minimum,
        "max": histogram.maximum,
    }


def to_json(histogram: LatencyHistogram) -> str:
    """Serialize ``histogram`` to canonical JSON (sorted keys, compact)."""
    return json.dumps(to_dict(histogram), sort_keys=True, separators=(",", ":"), allow_nan=False)


def histogram_from_dict(record: Mapping[str, Any]) -> LatencyHistogram:
    """Rebuild a histogram from a record produced by :func:`to_dict`."""
    if not isinstance(record, Mapping):
        raise ValueError("record must be a mapping")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(map(str, keys - _RECORD_KEYS))
        raise ValueError(f"malformed histogram record: missing={missing} extra={extra}")
    for key in ("bounds", "counts"):
        if not isinstance(record[key], list):
            raise ValueError(f"record field {key!r} must be a list")
    return LatencyHistogram(
        bounds=tuple(record["bounds"]),
        counts=tuple(record["counts"]),
        count=record["count"],
        total=record["total"],
        minimum=record["min"],
        maximum=record["max"],
    )
