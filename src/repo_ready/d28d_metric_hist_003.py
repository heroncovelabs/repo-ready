"""Deterministic fixed-bucket latency histogram (variant d28d-003).

Pure standard library.  A :class:`LatencyHistogram` counts non-negative
latency samples into buckets defined by strictly increasing, positive upper
``bounds``.  Bucket ``i`` holds samples in ``(bounds[i - 1], bounds[i]]``
(the first bucket starts at ``0``), and one extra overflow bucket holds
samples greater than ``bounds[-1]``.

- :func:`build_histogram` counts samples into a histogram;
- :func:`percentile` estimates a percentile by linear interpolation inside
  the bucket holding the requested rank, clamped to the observed min/max;
- :func:`merge_histograms` adds histograms sharing the same bounds;
- :func:`histogram_to_json` / :func:`histogram_from_json` export and load a
  canonical JSON document with sorted keys, so equal histograms always
  serialise to the same text.

The sample sum uses :func:`math.fsum`, so results do not depend on sample order.
Invalid input raises :class:`ValueError`.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "LatencyHistogram",
    "build_histogram",
    "histogram_from_json",
    "histogram_to_json",
    "merge_histograms",
    "percentile",
]


@dataclass(frozen=True)
class LatencyHistogram:
    """Bucket counts for ``bounds``; ``counts`` has one extra overflow bucket.

    ``minimum`` and ``maximum`` are ``None`` when the histogram is empty.
    """

    bounds: tuple[float, ...]
    counts: tuple[int, ...]
    total: int
    sum: float
    minimum: float | None
    maximum: float | None

    def __post_init__(self) -> None:
        _validate_bounds(self.bounds)
        if len(self.counts) != len(self.bounds) + 1:
            raise ValueError(
                f"counts must have {len(self.bounds) + 1} entries, got {len(self.counts)}"
            )
        for count in self.counts:
            if not _is_int(count) or count < 0:
                raise ValueError(f"bucket counts must be non-negative integers, got {count!r}")
        if not _is_int(self.total) or self.total != sum(self.counts):
            raise ValueError(f"total {self.total!r} does not match bucket counts")
        if self.total == 0:
            if self.sum != 0 or self.minimum is not None or self.maximum is not None:
                raise ValueError("an empty histogram must have sum 0 and no min/max")
            return
        for field in ("sum", "minimum", "maximum"):
            _validate_sample(getattr(self, field), field)
        if not self.minimum <= self.maximum:  # type: ignore[operator]
            raise ValueError(f"minimum {self.minimum!r} exceeds maximum {self.maximum!r}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_sample(value: object, field: str) -> float:
    if not _is_number(value) or not math.isfinite(value) or value < 0:  # type: ignore[arg-type]
        raise ValueError(f"{field} must be a finite non-negative number, got {value!r}")
    return float(value)  # type: ignore[arg-type]


def _validate_bounds(bounds: Sequence[object]) -> tuple[float, ...]:
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence) or not bounds:
        raise ValueError(f"bounds must be a non-empty sequence of numbers, got {bounds!r}")
    validated = tuple(_validate_sample(bound, "bound") for bound in bounds)
    if validated[0] <= 0:
        raise ValueError(f"bounds must be positive, got {validated[0]!r}")
    for lower, upper in zip(validated, validated[1:]):
        if upper <= lower:
            raise ValueError(f"bounds must be strictly increasing, got {lower!r} then {upper!r}")
    return validated


def build_histogram(samples: Iterable[object], *, bounds: Sequence[float]) -> LatencyHistogram:
    """Count ``samples`` into the buckets defined by ``bounds``.

    A sample equal to a bound falls into that bound's bucket.  Raises
    :class:`ValueError` for invalid bounds or a sample that is not a finite,
    non-negative number.
    """
    edges = _validate_bounds(bounds)
    values = [_validate_sample(sample, "sample") for sample in samples]
    counts = [0] * (len(edges) + 1)
    for value in values:
        counts[bisect_left(edges, value)] += 1
    return LatencyHistogram(
        bounds=edges,
        counts=tuple(counts),
        total=len(values),
        sum=math.fsum(values),
        minimum=min(values) if values else None,
        maximum=max(values) if values else None,
    )


def percentile(histogram: LatencyHistogram, q: float) -> float | None:
    """Estimate the ``q``-th percentile (``0 <= q <= 100``) of ``histogram``.

    The rank ``q / 100 * total`` is located in its bucket and interpolated
    linearly between the bucket edges, narrowed to the observed minimum and
    maximum.  ``percentile(h, 0)`` is the minimum and ``percentile(h, 100)``
    the maximum.  Returns ``None`` for an empty histogram.
    """
    if not _is_number(q) or not 0 <= q <= 100:
        raise ValueError(f"q must be a number between 0 and 100, got {q!r}")
    if histogram.total == 0:
        return None
    assert histogram.minimum is not None and histogram.maximum is not None
    rank = q / 100 * histogram.total
    cumulative = 0
    for index, count in enumerate(histogram.counts):
        if count == 0 or cumulative + count < rank:
            cumulative += count
            continue
        lower = histogram.bounds[index - 1] if index else 0.0
        upper = histogram.bounds[index] if index < len(histogram.bounds) else math.inf
        lower = max(lower, histogram.minimum)
        upper = min(upper, histogram.maximum)
        return lower + (upper - lower) * (rank - cumulative) / count
    return histogram.maximum  # pragma: no cover - rank never exceeds total


def merge_histograms(first: LatencyHistogram, *others: LatencyHistogram) -> LatencyHistogram:
    """Return the sum of ``first`` and ``others``, which must share bounds."""
    histograms = (first, *others)
    for other in others:
        if other.bounds != first.bounds:
            raise ValueError(f"cannot merge histograms with bounds {first.bounds} and {other.bounds}")
    filled = [h for h in histograms if h.total]
    return LatencyHistogram(
        bounds=first.bounds,
        counts=tuple(sum(column) for column in zip(*(h.counts for h in histograms))),
        total=sum(h.total for h in histograms),
        sum=math.fsum(h.sum for h in histograms),
        minimum=min(h.minimum for h in filled) if filled else None,  # type: ignore[type-var]
        maximum=max(h.maximum for h in filled) if filled else None,  # type: ignore[type-var]
    )


def histogram_to_json(histogram: LatencyHistogram) -> str:
    """Serialise ``histogram`` as canonical JSON with sorted keys."""
    document = {
        "bounds": list(histogram.bounds),
        "counts": list(histogram.counts),
        "max": histogram.maximum,
        "min": histogram.minimum,
        "sum": histogram.sum,
        "total": histogram.total,
    }
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


_JSON_KEYS = frozenset({"bounds", "counts", "max", "min", "sum", "total"})


def histogram_from_json(text: str) -> LatencyHistogram:
    """Load a histogram written by :func:`histogram_to_json`.

    Raises :class:`ValueError` for invalid JSON, missing or unknown keys, or
    values that do not form a consistent histogram.
    """
    try:
        document = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"histogram is not valid JSON: {exc}") from None
    if not isinstance(document, Mapping) or set(document) != _JSON_KEYS:
        raise ValueError(f"histogram JSON must be an object with keys {sorted(_JSON_KEYS)}")
    for key in ("bounds", "counts"):
        if not isinstance(document[key], list):
            raise ValueError(f"{key} must be a list, got {document[key]!r}")
    return LatencyHistogram(
        bounds=_validate_bounds(document["bounds"]),
        counts=tuple(document["counts"]),
        total=document["total"],
        sum=document["sum"],
        minimum=document["min"],
        maximum=document["max"],
    )
