"""Deterministic UTC time-window rollups for metric samples (variant d28c-215).

Each sample is either a :class:`MetricSample` or a mapping with a
``timestamp`` and a ``value``::

    {"timestamp": 1700000000, "value": 12.5}

A timestamp is a timezone-aware :class:`~datetime.datetime` (converted to UTC)
or a finite number of seconds since the Unix epoch.  Values are finite numbers;
booleans are rejected for both fields.

Two rollup shapes are supported:

* :func:`tumbling_rollup` buckets samples into consecutive, non-overlapping
  windows aligned to ``origin`` and spanning the first to the last sample.
* :func:`fixed_rollup` buckets samples into the windows of an explicit
  ``[start, end)`` range; samples outside the range are counted as dropped.

With ``fill_gaps`` enabled, windows without samples are emitted as empty
buckets so the series is contiguous.  Every bucket reports count, total, min,
max, mean and nearest-rank p50/p95.  Buckets are always ordered by start time,
independent of input ordering.  Malformed input raises
:class:`WindowRollupError` naming the offending record index.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
DEFAULT_MAX_BUCKETS = 10_000

Timestamp = datetime | int | float


class WindowRollupError(ValueError):
    """Raised when rollup input or parameters are invalid."""


@dataclass(frozen=True)
class MetricSample:
    """One metric observation at a point in time."""

    timestamp: Timestamp
    value: float


@dataclass(frozen=True)
class WindowBucket:
    """Aggregated statistics for one ``[start, end)`` UTC window."""

    start: datetime
    end: datetime
    count: int
    total: float
    minimum: float | None
    maximum: float | None
    mean: float | None
    p50: float | None
    p95: float | None

    @property
    def is_gap(self) -> bool:
        """True when the window holds no samples (a gap-filled bucket)."""
        return self.count == 0


@dataclass(frozen=True)
class RollupResult:
    """Ordered buckets of a rollup plus the number of out-of-range samples."""

    window_s: int
    buckets: tuple[WindowBucket, ...]
    dropped: int = 0

    @property
    def sample_count(self) -> int:
        return sum(bucket.count for bucket in self.buckets)


def percentile(values: Sequence[float], pct: float) -> float:
    """Return the nearest-rank ``pct`` percentile of non-empty ``values``."""
    if not values:
        raise WindowRollupError("percentile requires at least one value")
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        raise WindowRollupError("percentile must be a number")
    if not 0 <= pct <= 100:
        raise WindowRollupError("percentile must be between 0 and 100")
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def tumbling_rollup(
    samples: Iterable[MetricSample | Mapping[str, Any]],
    window_s: int,
    *,
    origin: Timestamp = EPOCH,
    fill_gaps: bool = True,
    max_buckets: int = DEFAULT_MAX_BUCKETS,
) -> RollupResult:
    """Roll samples into tumbling windows aligned to ``origin``.

    The buckets span from the window holding the earliest sample to the window
    holding the latest one.  Empty input yields no buckets.
    """
    _check_window(window_s)
    _check_max_buckets(max_buckets)
    origin_s = _to_epoch_seconds(origin, "origin")
    points = _parse_samples(samples)
    grouped = _group(points, origin_s, window_s)
    if not grouped:
        return RollupResult(window_s=window_s, buckets=())
    first, last = min(grouped), max(grouped)
    indices = range(first, last + 1) if fill_gaps else sorted(grouped)
    if len(indices) > max_buckets:
        raise WindowRollupError("rollup would exceed max_buckets")
    buckets = tuple(
        _build_bucket(origin_s, window_s, index, grouped.get(index, [])) for index in indices
    )
    return RollupResult(window_s=window_s, buckets=buckets)


def fixed_rollup(
    samples: Iterable[MetricSample | Mapping[str, Any]],
    window_s: int,
    *,
    start: Timestamp,
    end: Timestamp,
    fill_gaps: bool = True,
    max_buckets: int = DEFAULT_MAX_BUCKETS,
) -> RollupResult:
    """Roll samples into the windows of the fixed range ``[start, end)``.

    The range length must be a positive whole multiple of ``window_s``.
    Samples before ``start`` or at/after ``end`` are counted in ``dropped``.
    """
    _check_window(window_s)
    _check_max_buckets(max_buckets)
    start_s = _to_epoch_seconds(start, "start")
    end_s = _to_epoch_seconds(end, "end")
    span = end_s - start_s
    if span <= 0:
        raise WindowRollupError("end must be after start")
    if span % window_s:
        raise WindowRollupError("range length must be a multiple of window_s")
    bucket_total = int(span // window_s)
    if bucket_total > max_buckets:
        raise WindowRollupError("rollup would exceed max_buckets")
    points = _parse_samples(samples)
    in_range = [(ts, value) for ts, value in points if start_s <= ts < end_s]
    grouped = _group(in_range, start_s, window_s)
    indices = range(bucket_total) if fill_gaps else sorted(grouped)
    buckets = tuple(
        _build_bucket(start_s, window_s, index, grouped.get(index, [])) for index in indices
    )
    return RollupResult(
        window_s=window_s, buckets=buckets, dropped=len(points) - len(in_range)
    )


def _check_window(window_s: int) -> None:
    if isinstance(window_s, bool) or not isinstance(window_s, int):
        raise WindowRollupError("window_s must be an integer number of seconds")
    if window_s <= 0:
        raise WindowRollupError("window_s must be positive")


def _check_max_buckets(max_buckets: int) -> None:
    if isinstance(max_buckets, bool) or not isinstance(max_buckets, int):
        raise WindowRollupError("max_buckets must be an integer")
    if max_buckets <= 0:
        raise WindowRollupError("max_buckets must be positive")


def _to_epoch_seconds(value: Any, field: str) -> float:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise WindowRollupError(f"{field} must be timezone-aware")
        return (value - EPOCH).total_seconds()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WindowRollupError(f"{field} must be a datetime or epoch seconds")
    if not math.isfinite(value):
        raise WindowRollupError(f"{field} must be finite")
    return value


def _parse_samples(samples: Iterable[Any]) -> list[tuple[float, float]]:
    if isinstance(samples, (str, bytes, Mapping)) or not isinstance(samples, Iterable):
        raise WindowRollupError("samples must be an iterable of records")
    points: list[tuple[float, float]] = []
    for index, record in enumerate(samples):
        if isinstance(record, MetricSample):
            raw_ts, raw_value = record.timestamp, record.value
        elif isinstance(record, Mapping):
            if "timestamp" not in record or "value" not in record:
                raise WindowRollupError(f"record {index} needs 'timestamp' and 'value'")
            raw_ts, raw_value = record["timestamp"], record["value"]
        else:
            raise WindowRollupError(f"record {index} must be a MetricSample or mapping")
        ts = _to_epoch_seconds(raw_ts, f"record {index} timestamp")
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise WindowRollupError(f"record {index} value must be a number")
        if not math.isfinite(raw_value):
            raise WindowRollupError(f"record {index} value must be finite")
        points.append((ts, float(raw_value)))
    return points


def _group(
    points: Iterable[tuple[float, float]], origin_s: float, window_s: int
) -> dict[int, list[float]]:
    grouped: dict[int, list[float]] = {}
    for ts, value in points:
        grouped.setdefault(math.floor((ts - origin_s) / window_s), []).append(value)
    return grouped


def _build_bucket(
    origin_s: float, window_s: int, index: int, values: list[float]
) -> WindowBucket:
    start = EPOCH + timedelta(seconds=origin_s + index * window_s)
    end = start + timedelta(seconds=window_s)
    if not values:
        return WindowBucket(start, end, 0, 0.0, None, None, None, None, None)
    total = math.fsum(values)
    return WindowBucket(
        start=start,
        end=end,
        count=len(values),
        total=total,
        minimum=min(values),
        maximum=max(values),
        mean=total / len(values),
        p50=percentile(values, 50),
        p95=percentile(values, 95),
    )
