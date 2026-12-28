"""Fixed-bucket latency histogram (metric_hist variant d28d-153).

A histogram is defined by strictly increasing, finite, non-negative upper
bucket bounds.  A sample ``v`` falls into the first bucket whose bound
satisfies ``v <= bound`` (Prometheus ``le`` semantics); samples above the last
bound land in a trailing overflow bucket, so there is always one more count
than there are bounds.

Histograms are immutable.  ``build_histogram`` creates one from samples,
``merge_histograms`` combines histograms with identical bounds,
``percentile`` estimates a quantile by linear interpolation inside the
matching bucket, and ``to_json``/``from_json`` round-trip a canonical,
deterministic JSON document.  Everything uses only the standard library.
"""

from __future__ import annotations

import bisect
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SCHEMA_VERSION = 1

_FIELDS = frozenset({"version", "bounds", "counts", "sum", "min", "max"})


@dataclass(frozen=True)
class LatencyHistogram:
    """Immutable bucket counts plus summary statistics.

    ``counts[i]`` counts samples in ``(bounds[i - 1], bounds[i]]`` (the first
    bucket starts at 0) and ``counts[-1]`` counts samples above
    ``bounds[-1]``.  ``min_value`` and ``max_value`` are ``None`` only when the
    histogram is empty.
    """

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    sum: float = 0.0
    min_value: float | None = None
    max_value: float | None = None

    def __post_init__(self) -> None:
        _validate_bounds(self.bounds)
        if not isinstance(self.counts, tuple):
            raise TypeError("counts must be a tuple")
        if len(self.counts) != len(self.bounds) + 1:
            raise ValueError("counts must have exactly one more entry than bounds")
        for count in self.counts:
            if isinstance(count, bool) or not isinstance(count, int):
                raise TypeError("counts must be integers")
            if count < 0:
                raise ValueError("counts must be non-negative")
        _check_sample(self.sum, "sum")
        if self.total == 0:
            if self.min_value is not None or self.max_value is not None or self.sum:
                raise ValueError("empty histogram must have sum 0 and no min/max")
            return
        if self.min_value is None or self.max_value is None:
            raise ValueError("non-empty histogram requires min and max")
        _check_sample(self.min_value, "min")
        _check_sample(self.max_value, "max")
        if self.min_value > self.max_value:
            raise ValueError("min must not exceed max")
        if _bucket_index(self.bounds, self.min_value) != _first_nonempty(self.counts):
            raise ValueError("min does not fall in the first non-empty bucket")
        if _bucket_index(self.bounds, self.max_value) != _last_nonempty(self.counts):
            raise ValueError("max does not fall in the last non-empty bucket")

    @property
    def total(self) -> int:
        """Number of recorded samples."""
        return sum(self.counts)

    @property
    def mean(self) -> float | None:
        """Arithmetic mean of the samples, or ``None`` when empty."""
        return self.sum / self.total if self.total else None


def build_histogram(
    bounds: Sequence[float], samples: Iterable[float] = ()
) -> LatencyHistogram:
    """Return a histogram over ``bounds`` populated with ``samples``.

    Raises ``TypeError`` for non-numeric values (including ``bool``) and
    ``ValueError`` for negative, NaN or infinite values or invalid bounds.
    """
    frozen_bounds = _freeze_bounds(bounds)
    counts = [0] * (len(frozen_bounds) + 1)
    total = 0.0
    low: float | None = None
    high: float | None = None
    for sample in samples:
        value = _check_sample(sample, "sample")
        counts[_bucket_index(frozen_bounds, value)] += 1
        total += value
        low = value if low is None else min(low, value)
        high = value if high is None else max(high, value)
    return LatencyHistogram(frozen_bounds, tuple(counts), total, low, high)


def merge_histograms(*histograms: LatencyHistogram) -> LatencyHistogram:
    """Combine histograms that share identical bounds.

    Raises ``ValueError`` when called without histograms or when bounds differ.
    """
    if not histograms:
        raise ValueError("at least one histogram is required")
    for hist in histograms:
        if not isinstance(hist, LatencyHistogram):
            raise TypeError("can only merge LatencyHistogram instances")
    bounds = histograms[0].bounds
    if any(hist.bounds != bounds for hist in histograms[1:]):
        raise ValueError("histograms must have identical bounds")
    counts = tuple(sum(column) for column in zip(*(h.counts for h in histograms)))
    lows = [h.min_value for h in histograms if h.min_value is not None]
    highs = [h.max_value for h in histograms if h.max_value is not None]
    return LatencyHistogram(
        bounds,
        counts,
        math.fsum(h.sum for h in histograms),
        min(lows) if lows else None,
        max(highs) if highs else None,
    )


def percentile(hist: LatencyHistogram, q: float) -> float | None:
    """Estimate the ``q``-th percentile (0-100) of ``hist``.

    The target rank ``q / 100 * total`` is located in a bucket and the value
    is interpolated linearly between that bucket's lower and upper edge.  Edges
    are clamped to the observed min and max, so the overflow bucket ends at
    ``max_value`` and results never leave the observed range.  Returns
    ``None`` for an empty histogram.
    """
    if isinstance(q, bool) or not isinstance(q, (int, float)):
        raise TypeError("q must be a number")
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    if hist.min_value is None or hist.max_value is None:
        return None
    if q == 0:
        return hist.min_value
    rank = q / 100 * hist.total
    cumulative = 0
    index = 0
    for index, count in enumerate(hist.counts):
        if count and cumulative + count >= rank:
            break
        cumulative += count
    lower = hist.bounds[index - 1] if index > 0 else 0.0
    upper = hist.bounds[index] if index < len(hist.bounds) else hist.max_value
    lower = max(lower, hist.min_value)
    upper = min(upper, hist.max_value)
    fraction = (rank - cumulative) / hist.counts[index]
    return lower + (upper - lower) * fraction


def to_dict(hist: LatencyHistogram) -> dict[str, Any]:
    """Return a JSON-compatible mapping describing ``hist``."""
    return {
        "version": SCHEMA_VERSION,
        "bounds": list(hist.bounds),
        "counts": list(hist.counts),
        "sum": hist.sum,
        "min": hist.min_value,
        "max": hist.max_value,
    }


def to_json(hist: LatencyHistogram) -> str:
    """Return canonical JSON (sorted keys, compact separators) for ``hist``."""
    return json.dumps(to_dict(hist), sort_keys=True, separators=(",", ":"))


def from_dict(record: Mapping[str, Any]) -> LatencyHistogram:
    """Rebuild a histogram from ``to_dict`` output, validating every field."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    keys = set(record)
    if keys != _FIELDS:
        missing = sorted(_FIELDS - keys)
        unknown = sorted(str(key) for key in keys - _FIELDS)
        raise ValueError(f"malformed record: missing={missing} unknown={unknown}")
    if record["version"] != SCHEMA_VERSION or isinstance(record["version"], bool):
        raise ValueError("unsupported histogram version")
    for name in ("bounds", "counts"):
        if not isinstance(record[name], list):
            raise TypeError(f"{name} must be a list")
    return LatencyHistogram(
        _freeze_bounds(record["bounds"]),
        tuple(record["counts"]),
        _check_sample(record["sum"], "sum"),
        None if record["min"] is None else _check_sample(record["min"], "min"),
        None if record["max"] is None else _check_sample(record["max"], "max"),
    )


def from_json(text: str) -> LatencyHistogram:
    """Parse a histogram from JSON produced by ``to_json``."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    try:
        record = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid histogram JSON") from exc
    return from_dict(record)


def _check_sample(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return float(value)


def _freeze_bounds(bounds: Sequence[float]) -> tuple[float, ...]:
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence):
        raise TypeError("bounds must be a sequence of numbers")
    frozen = tuple(_check_sample(bound, "bound") for bound in bounds)
    _validate_bounds(frozen)
    return frozen


def _validate_bounds(bounds: tuple[float, ...]) -> None:
    if not isinstance(bounds, tuple):
        raise TypeError("bounds must be a tuple")
    if not bounds:
        raise ValueError("at least one bucket bound is required")
    for bound in bounds:
        _check_sample(bound, "bound")
    if any(a >= b for a, b in zip(bounds, bounds[1:])):
        raise ValueError("bounds must be strictly increasing")


def _bucket_index(bounds: tuple[float, ...], value: float) -> int:
    return bisect.bisect_left(bounds, value)


def _first_nonempty(counts: tuple[int, ...]) -> int:
    return next(i for i, count in enumerate(counts) if count)


def _last_nonempty(counts: tuple[int, ...]) -> int:
    return max(i for i, count in enumerate(counts) if count)
