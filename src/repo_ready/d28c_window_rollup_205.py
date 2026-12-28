"""Deterministic UTC time-window rollups for metric samples (variant d28c-205).

Each record is a mapping with a ``metric`` (non-empty string), a ``value``
(finite number) and a ``timestamp`` that is either a timezone-aware
``datetime`` or a finite number of seconds since the Unix epoch::

    {"metric": "latency_ms", "value": 12.5, "timestamp": 1700000000}

Two rollups are provided:

* :func:`rollup_fixed` aggregates every metric over one explicit window
  ``[start, end)``.
* :func:`rollup_tumbling` splits time into consecutive, non-overlapping
  windows of equal ``width`` aligned to the Unix epoch.  Missing windows
  between the first and last bucket of the range are filled with empty
  buckets so every metric has a contiguous series.

Malformed records are skipped and counted rather than raised, and records
outside an explicit range are counted separately.  Invalid parameters raise
``TypeError`` or ``ValueError``.  Buckets are ordered by metric name, then
window start, independent of input ordering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
MAX_BUCKETS = 100_000


@dataclass(frozen=True)
class WindowBucket:
    """Summary of one metric over the UTC window ``[start, end)``.

    Statistics are ``None`` when the bucket is empty (``count == 0``).
    """

    metric: str
    start: datetime
    end: datetime
    count: int
    total: float
    minimum: float | None
    maximum: float | None
    mean: float | None
    p50: float | None
    p95: float | None


@dataclass(frozen=True)
class RollupReport:
    """Result of :func:`rollup_fixed` and :func:`rollup_tumbling`."""

    buckets: tuple[WindowBucket, ...]
    accepted: int
    skipped: int
    out_of_range: int


def rollup_fixed(
    records: Sequence[Mapping[str, Any]], *, start: datetime, end: datetime
) -> RollupReport:
    """Aggregate each metric over the single window ``[start, end)``.

    Produces one bucket per metric seen inside the window; records outside
    it are counted in ``out_of_range``.

    Raises ``TypeError`` for a non-sequence ``records`` or non-aware
    ``start``/``end`` and ``ValueError`` if ``end`` is not after ``start``.
    """
    _check_records(records)
    start = _check_bound(start, "start")
    end = _check_bound(end, "end")
    if end <= start:
        raise ValueError("end must be after start")

    samples, skipped = _parse_records(records)
    values: dict[str, list[float]] = {}
    out_of_range = 0
    for metric, timestamp, value in samples:
        if start <= timestamp < end:
            values.setdefault(metric, []).append(value)
        else:
            out_of_range += 1

    buckets = tuple(
        _summarize(metric, start, end, values[metric]) for metric in sorted(values)
    )
    return RollupReport(
        buckets=buckets,
        accepted=len(samples) - out_of_range,
        skipped=skipped,
        out_of_range=out_of_range,
    )


def rollup_tumbling(
    records: Sequence[Mapping[str, Any]],
    *,
    width: timedelta,
    start: datetime | None = None,
    end: datetime | None = None,
) -> RollupReport:
    """Aggregate each metric into epoch-aligned tumbling windows of ``width``.

    Without ``start``/``end`` the range spans the windows holding the
    earliest and latest valid records.  With them, both must be given and
    aligned to ``width``; records outside ``[start, end)`` are counted in
    ``out_of_range``.  Every metric with at least one in-range record gets a
    bucket for every window in the range, empty ones included.

    Raises ``TypeError`` for wrongly typed arguments and ``ValueError`` for a
    non-positive ``width``, an incomplete, misaligned or empty range, or a
    range needing more than ``MAX_BUCKETS`` windows.
    """
    _check_records(records)
    if not isinstance(width, timedelta):
        raise TypeError("width must be a timedelta")
    if width <= timedelta(0):
        raise ValueError("width must be positive")
    if (start is None) != (end is None):
        raise ValueError("start and end must be given together")
    if start is not None and end is not None:
        start = _check_bound(start, "start")
        end = _check_bound(end, "end")
        if end <= start:
            raise ValueError("end must be after start")
        if (start - EPOCH) % width or (end - EPOCH) % width:
            raise ValueError("start and end must be aligned to width")

    samples, skipped = _parse_records(records)
    if start is not None and end is not None:
        first, last = (start - EPOCH) // width, (end - EPOCH) // width - 1
        in_range = [s for s in samples if start <= s[1] < end]
    elif samples:
        indexes = [(timestamp - EPOCH) // width for _, timestamp, _ in samples]
        first, last = min(indexes), max(indexes)
        in_range = samples
    else:
        return RollupReport(buckets=(), accepted=0, skipped=skipped, out_of_range=0)

    if last - first + 1 > MAX_BUCKETS:
        raise ValueError("range exceeds the maximum number of buckets")

    values: dict[str, dict[int, list[float]]] = {}
    for metric, timestamp, value in in_range:
        index = (timestamp - EPOCH) // width
        values.setdefault(metric, {}).setdefault(index, []).append(value)

    buckets = []
    for metric in sorted(values):
        series = values[metric]
        for index in range(first, last + 1):
            window_start = EPOCH + width * index
            buckets.append(
                _summarize(
                    metric, window_start, window_start + width, series.get(index, [])
                )
            )
    return RollupReport(
        buckets=tuple(buckets),
        accepted=len(in_range),
        skipped=skipped,
        out_of_range=len(samples) - len(in_range),
    )


def _check_records(records: object) -> None:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")


def _check_bound(bound: object, name: str) -> datetime:
    """Return ``bound`` converted to UTC, requiring an aware ``datetime``."""
    if not isinstance(bound, datetime) or bound.utcoffset() is None:
        raise TypeError(f"{name} must be a timezone-aware datetime")
    return bound.astimezone(timezone.utc)


def _parse_records(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[str, datetime, float]], int]:
    """Return the valid ``(metric, timestamp, value)`` samples and a skip count."""
    samples = []
    skipped = 0
    for record in records:
        parsed = _parse_record(record)
        if parsed is None:
            skipped += 1
        else:
            samples.append(parsed)
    return samples, skipped


def _parse_record(record: object) -> tuple[str, datetime, float] | None:
    if not isinstance(record, Mapping):
        return None
    metric = record.get("metric")
    if not isinstance(metric, str) or not metric.strip():
        return None
    value = record.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    timestamp = _parse_timestamp(record.get("timestamp"))
    if timestamp is None:
        return None
    return metric.strip(), timestamp, value


def _parse_timestamp(raw: object) -> datetime | None:
    if isinstance(raw, datetime):
        if raw.utcoffset() is None:
            return None
        return raw.astimezone(timezone.utc)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    if isinstance(raw, float) and not math.isfinite(raw):
        return None
    try:
        return datetime.fromtimestamp(raw, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def _summarize(
    metric: str, start: datetime, end: datetime, values: list[float]
) -> WindowBucket:
    if not values:
        return WindowBucket(metric, start, end, 0, 0.0, None, None, None, None, None)
    ordered = sorted(values)
    total = math.fsum(ordered)
    return WindowBucket(
        metric=metric,
        start=start,
        end=end,
        count=len(ordered),
        total=total,
        minimum=ordered[0],
        maximum=ordered[-1],
        mean=total / len(ordered),
        p50=_percentile(ordered, 0.50),
        p95=_percentile(ordered, 0.95),
    )


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Linearly interpolated percentile of non-empty ``sorted_values``."""
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight
