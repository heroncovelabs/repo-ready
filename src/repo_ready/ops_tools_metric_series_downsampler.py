"""Downsample high-frequency operational metrics into fixed time buckets.

``downsample`` groups ``(timestamp, value)`` samples into consecutive,
fixed-width time buckets aligned to ``origin`` and summarises each bucket with
its ``min``, ``avg``, ``max`` and ``count``.  A sample at ``timestamp`` falls in
the bucket ``[start, start + bucket_seconds)`` where::

    start = origin + floor((timestamp - origin) / bucket_seconds) * bucket_seconds

Only buckets that received at least one sample are returned, ordered by start
time, so input order never affects the output.  Averages use ``math.fsum`` to
avoid order-dependent rounding.  Only the Python standard library is used, so
the same logic runs unchanged in a public repo or a private repo.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MetricBucket",
    "MetricPoint",
    "downsample",
]


def _check_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return value


@dataclass(frozen=True)
class MetricPoint:
    """One metric sample: a timestamp in seconds and its observed value."""

    timestamp: float
    value: float

    def __post_init__(self) -> None:
        _check_number(self.timestamp, "timestamp")
        _check_number(self.value, "value")


@dataclass(frozen=True)
class MetricBucket:
    """Summary of the samples in the half-open interval ``[start, end)``."""

    start: float
    end: float
    count: int
    min: float
    avg: float
    max: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation with a stable key order."""
        return {
            "start": self.start,
            "end": self.end,
            "count": self.count,
            "min": self.min,
            "avg": self.avg,
            "max": self.max,
        }


def _coerce_point(point: object, index: int) -> MetricPoint:
    if isinstance(point, MetricPoint):
        return point
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise TypeError(
            f"point {index} must be a MetricPoint or a (timestamp, value) pair"
        )
    timestamp, value = point
    try:
        return MetricPoint(timestamp, value)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"point {index}: {exc}") from None


def downsample(
    points: Iterable[MetricPoint | tuple[float, float]],
    bucket_seconds: float,
    *,
    origin: float = 0,
) -> list[MetricBucket]:
    """Aggregate ``points`` into fixed ``bucket_seconds``-wide buckets.

    ``points`` may mix :class:`MetricPoint` instances and ``(timestamp,
    value)`` pairs.  Buckets are aligned to ``origin``; samples earlier than
    ``origin`` land in buckets with a start before it.

    Raises ``TypeError`` for non-numeric or malformed input and ``ValueError``
    for non-finite numbers or a non-positive ``bucket_seconds``.
    """
    _check_number(bucket_seconds, "bucket_seconds")
    if bucket_seconds <= 0:
        raise ValueError("bucket_seconds must be positive")
    _check_number(origin, "origin")
    if isinstance(points, (str, bytes)) or not isinstance(points, Iterable):
        raise TypeError("points must be an iterable of samples")

    grouped: dict[int, list[float]] = {}
    for index, raw in enumerate(points):
        point = _coerce_point(raw, index)
        slot = math.floor((point.timestamp - origin) / bucket_seconds)
        grouped.setdefault(slot, []).append(point.value)

    buckets: list[MetricBucket] = []
    for slot in sorted(grouped):
        values = grouped[slot]
        start = origin + slot * bucket_seconds
        buckets.append(
            MetricBucket(
                start=start,
                end=start + bucket_seconds,
                count=len(values),
                min=min(values),
                avg=math.fsum(values) / len(values),
                max=max(values),
            )
        )
    return buckets
