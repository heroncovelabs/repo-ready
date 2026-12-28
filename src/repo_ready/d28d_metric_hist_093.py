"""Deterministic fixed-bucket latency histogram (variant d28d-093).

A histogram is defined by strictly increasing, finite, positive bucket upper
bounds.  A sample ``v`` falls into the first bucket whose bound satisfies
``v <= bound``; samples above the last bound land in a trailing overflow
bucket, so ``counts`` always has ``len(bounds) + 1`` entries::

    hist = build_histogram([3.0, 12.0, 250.0], bounds=(10.0, 100.0))
    hist.counts == (1, 1, 1)

``percentile`` linearly interpolates inside the bucket holding the requested
rank, clamped to the observed minimum and maximum.  ``merge_histograms``
combines histograms with identical bounds and ``histogram_to_json`` emits a
canonical, key-sorted JSON document.  Results never depend on sample order.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_RECORD_KEY = "latency_ms"


@dataclass(frozen=True)
class LatencyHistogram:
    """Immutable fixed-bucket histogram.

    ``counts[i]`` counts samples in ``(bounds[i - 1], bounds[i]]`` (the first
    bucket starts at zero) and ``counts[-1]`` counts samples above
    ``bounds[-1]``.  ``minimum`` and ``maximum`` are ``None`` when empty.
    """

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    total: float
    minimum: float | None
    maximum: float | None

    @property
    def count(self) -> int:
        """Number of recorded samples."""
        return sum(self.counts)


@dataclass(frozen=True)
class RecordHistogram:
    """Result of :func:`histogram_from_records`."""

    histogram: LatencyHistogram
    skipped: int


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_sample(value: object) -> float:
    if not _is_number(value):
        raise TypeError("latency samples must be int or float")
    sample = float(value)  # type: ignore[arg-type]
    if not math.isfinite(sample) or sample < 0:
        raise ValueError("latency samples must be finite and non-negative")
    return sample


def validate_bounds(bounds: Sequence[float]) -> tuple[float, ...]:
    """Return ``bounds`` as a tuple of floats after strict validation."""
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence):
        raise TypeError("bounds must be a sequence of numbers")
    if not bounds:
        raise ValueError("bounds must not be empty")
    result: list[float] = []
    for bound in bounds:
        if not _is_number(bound):
            raise TypeError("bounds must be int or float")
        value = float(bound)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("bounds must be finite and positive")
        if result and value <= result[-1]:
            raise ValueError("bounds must be strictly increasing")
        result.append(value)
    return tuple(result)


def empty_histogram(bounds: Sequence[float]) -> LatencyHistogram:
    """Return a histogram with ``bounds`` and no samples."""
    valid = validate_bounds(bounds)
    return LatencyHistogram(
        bounds=valid,
        counts=(0,) * (len(valid) + 1),
        total=0.0,
        minimum=None,
        maximum=None,
    )


def build_histogram(
    samples: Iterable[float], bounds: Sequence[float]
) -> LatencyHistogram:
    """Bucket ``samples`` into a histogram with the given upper ``bounds``.

    Raises ``TypeError`` for non-numeric samples (including ``bool``) and
    ``ValueError`` for negative, NaN or infinite samples.
    """
    if isinstance(samples, (str, bytes, Mapping)):
        raise TypeError("samples must be an iterable of numbers")
    valid_bounds = validate_bounds(bounds)
    values = sorted(_validate_sample(sample) for sample in samples)
    counts = [0] * (len(valid_bounds) + 1)
    for value in values:
        counts[bisect_left(valid_bounds, value)] += 1
    return LatencyHistogram(
        bounds=valid_bounds,
        counts=tuple(counts),
        total=math.fsum(values),
        minimum=values[0] if values else None,
        maximum=values[-1] if values else None,
    )


def histogram_from_records(
    records: Iterable[object],
    bounds: Sequence[float],
    *,
    key: str = DEFAULT_RECORD_KEY,
) -> RecordHistogram:
    """Build a histogram from mapping records holding a latency under ``key``.

    Records that are not mappings, lack ``key`` or hold an invalid sample are
    skipped and counted instead of raising.
    """
    if not isinstance(key, str) or not key:
        raise ValueError("key must be a non-empty string")
    samples: list[float] = []
    skipped = 0
    for record in records:
        if not isinstance(record, Mapping) or key not in record:
            skipped += 1
            continue
        try:
            samples.append(_validate_sample(record[key]))
        except (TypeError, ValueError):
            skipped += 1
    return RecordHistogram(histogram=build_histogram(samples, bounds), skipped=skipped)


def percentile(histogram: LatencyHistogram, q: float) -> float | None:
    """Estimate the ``q``-th percentile (0-100) by in-bucket interpolation.

    Returns ``None`` for an empty histogram.  The estimate is clamped to the
    observed minimum and maximum; ``q == 0`` and ``q == 100`` return them
    exactly.
    """
    if not _is_number(q) or not math.isfinite(q) or not 0 <= q <= 100:
        raise ValueError("q must be a number between 0 and 100")
    total_count = histogram.count
    if total_count == 0 or histogram.minimum is None or histogram.maximum is None:
        return None
    if q == 0:
        return histogram.minimum
    rank = q / 100 * total_count
    cumulative = 0
    for index, bucket_count in enumerate(histogram.counts):
        if bucket_count == 0:
            continue
        if cumulative + bucket_count >= rank:
            lower = histogram.bounds[index - 1] if index > 0 else 0.0
            upper = (
                histogram.bounds[index]
                if index < len(histogram.bounds)
                else histogram.maximum
            )
            lower = max(lower, histogram.minimum)
            upper = min(upper, histogram.maximum)
            fraction = (rank - cumulative) / bucket_count
            return lower + (upper - lower) * fraction
        cumulative += bucket_count
    return histogram.maximum


def merge_histograms(
    first: LatencyHistogram, second: LatencyHistogram
) -> LatencyHistogram:
    """Combine two histograms that share identical bounds."""
    if first.bounds != second.bounds:
        raise ValueError("cannot merge histograms with different bounds")
    minima = [v for v in (first.minimum, second.minimum) if v is not None]
    maxima = [v for v in (first.maximum, second.maximum) if v is not None]
    return LatencyHistogram(
        bounds=first.bounds,
        counts=tuple(a + b for a, b in zip(first.counts, second.counts)),
        total=math.fsum((first.total, second.total)),
        minimum=min(minima) if minima else None,
        maximum=max(maxima) if maxima else None,
    )


def histogram_to_dict(histogram: LatencyHistogram) -> dict[str, Any]:
    """Return a JSON-serialisable dict; the overflow bucket has ``le: "+Inf"``."""
    labels: list[float | str] = [*histogram.bounds, "+Inf"]
    return {
        "buckets": [
            {"le": label, "count": count}
            for label, count in zip(labels, histogram.counts)
        ],
        "count": histogram.count,
        "max": histogram.maximum,
        "min": histogram.minimum,
        "sum": histogram.total,
        "variant": "d28d-093",
    }


def histogram_to_json(histogram: LatencyHistogram) -> str:
    """Serialise ``histogram`` to canonical, key-sorted compact JSON."""
    return json.dumps(
        histogram_to_dict(histogram), sort_keys=True, separators=(",", ":")
    )
