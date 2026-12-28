"""Fixed and tumbling UTC time-window rollups for metric samples (variant d28c-085).

Each record is a mapping with a ``timestamp`` and a ``value``::

    {"timestamp": 1700000000, "value": 12.5}
    {"timestamp": datetime(2023, 11, 14, tzinfo=timezone.utc), "value": 3}

``timestamp`` is either a finite number of seconds since the Unix epoch or a
timezone-aware :class:`~datetime.datetime`; naive datetimes are rejected so a
local time can never be mistaken for UTC.  ``value`` is a finite number.

Two windowing modes are provided:

* :func:`tumbling_rollup` aligns buckets to multiples of ``width_s`` since the
  epoch and spans from the first to the last populated bucket (optionally
  widened or clipped by ``start``/``end``).
* :func:`fixed_rollup` partitions an explicit ``[start, end)`` range into
  buckets anchored at ``start``; samples outside the range are counted as
  ``dropped``.

In both modes every bucket in the span is emitted, so gaps appear as empty
buckets with ``filled=True``.  Buckets are ordered by start time and their
statistics (including linearly interpolated p50/p95) are independent of input
ordering.  Malformed records raise :class:`ValueError` naming the offending
index without echoing the record contents.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

MAX_BUCKETS = 100_000

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class WindowBucket:
    """Statistics for one ``[start, end)`` window.

    Empty (gap-filled) buckets have ``count == 0``, ``total == 0.0`` and
    ``None`` for every other statistic.
    """

    start: datetime
    end: datetime
    count: int
    total: float
    minimum: float | None
    maximum: float | None
    mean: float | None
    p50: float | None
    p95: float | None
    filled: bool


@dataclass(frozen=True)
class RollupReport:
    """Result of :func:`tumbling_rollup` or :func:`fixed_rollup`."""

    buckets: tuple[WindowBucket, ...]
    width_s: int
    sample_count: int
    dropped: int
    filled_count: int


def tumbling_rollup(
    records: Sequence[Mapping[str, Any]],
    *,
    width_s: int,
    start: datetime | float | None = None,
    end: datetime | float | None = None,
) -> RollupReport:
    """Roll ``records`` up into epoch-aligned tumbling windows of ``width_s``.

    Without bounds the span covers the first through the last populated
    bucket.  ``start`` is floored and ``end`` ceiled to a bucket boundary;
    samples outside the resulting span are counted as dropped.  With no
    samples and no bounds the report has no buckets.
    """
    _check_width(width_s)
    samples = _parse_records(records)
    start_s = None if start is None else _to_epoch(start, "start")
    end_s = None if end is None else _to_epoch(end, "end")
    if start_s is not None and end_s is not None and end_s <= start_s:
        raise ValueError("end must be after start")

    if start_s is not None:
        first = math.floor(start_s / width_s)
    elif samples:
        first = math.floor(min(ts for ts, _ in samples) / width_s)
    else:
        first = None
    if end_s is not None:
        last = math.ceil(end_s / width_s) - 1
    elif samples:
        last = math.floor(max(ts for ts, _ in samples) / width_s)
    else:
        last = None

    if first is None or last is None:
        # No samples and at most one bound: there is no span to fill.
        return RollupReport((), width_s, 0, 0, 0)
    if last < first:
        # A single bound excludes every sample.
        return RollupReport((), width_s, 0, len(samples), 0)
    return _rollup(samples, origin_s=first * width_s, bucket_count=last - first + 1, width_s=width_s)


def fixed_rollup(
    records: Sequence[Mapping[str, Any]],
    *,
    start: datetime | float,
    end: datetime | float,
    width_s: int,
) -> RollupReport:
    """Roll ``records`` up into buckets of ``width_s`` anchored at ``start``.

    ``end - start`` must be a positive whole multiple of ``width_s``.  Samples
    outside ``[start, end)`` are counted as dropped.
    """
    _check_width(width_s)
    start_s = _to_epoch(start, "start")
    end_s = _to_epoch(end, "end")
    if end_s <= start_s:
        raise ValueError("end must be after start")
    span = end_s - start_s
    bucket_count = round(span / width_s)
    if not math.isclose(bucket_count * width_s, span, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("end - start must be a whole multiple of width_s")
    samples = _parse_records(records)
    return _rollup(samples, origin_s=start_s, bucket_count=bucket_count, width_s=width_s)


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Return the ``q``-th percentile (0-100) of ascending ``sorted_values``.

    Uses linear interpolation between closest ranks.
    """
    if not sorted_values:
        raise ValueError("percentile of empty sequence")
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 <= q <= 100:
        raise ValueError("q must be a number between 0 and 100")
    rank = (len(sorted_values) - 1) * q / 100
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_values[low])
    fraction = rank - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * fraction


def _rollup(
    samples: list[tuple[float, float]], *, origin_s: float, bucket_count: int, width_s: int
) -> RollupReport:
    if bucket_count > MAX_BUCKETS:
        raise ValueError(f"window span exceeds {MAX_BUCKETS} buckets")
    grouped: list[list[float]] = [[] for _ in range(bucket_count)]
    dropped = 0
    for ts, value in samples:
        index = math.floor((ts - origin_s) / width_s)
        if 0 <= index < bucket_count:
            grouped[index].append(value)
        else:
            dropped += 1
    buckets = tuple(
        _summarize(values, origin_s + i * width_s, width_s) for i, values in enumerate(grouped)
    )
    return RollupReport(
        buckets=buckets,
        width_s=width_s,
        sample_count=len(samples) - dropped,
        dropped=dropped,
        filled_count=sum(1 for bucket in buckets if bucket.filled),
    )


def _summarize(values: list[float], start_s: float, width_s: int) -> WindowBucket:
    start = _from_epoch(start_s)
    end = _from_epoch(start_s + width_s)
    if not values:
        return WindowBucket(start, end, 0, 0.0, None, None, None, None, None, True)
    ordered = sorted(values)
    total = math.fsum(ordered)
    return WindowBucket(
        start=start,
        end=end,
        count=len(ordered),
        total=total,
        minimum=ordered[0],
        maximum=ordered[-1],
        mean=total / len(ordered),
        p50=percentile(ordered, 50),
        p95=percentile(ordered, 95),
        filled=False,
    )


def _parse_records(records: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")
    samples: list[tuple[float, float]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} is not a mapping")
        if "timestamp" not in record or "value" not in record:
            raise ValueError(f"record {index} must have 'timestamp' and 'value'")
        ts = _to_epoch(record["timestamp"], f"record {index} timestamp")
        value = record["value"]
        if not _is_finite_number(value):
            raise ValueError(f"record {index} value must be a finite number")
        samples.append((ts, float(value)))
    return samples


def _to_epoch(value: object, label: str) -> float:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{label} must be timezone-aware")
        return (value - _EPOCH).total_seconds()
    if _is_finite_number(value):
        return float(value)  # type: ignore[arg-type]
    raise ValueError(f"{label} must be an aware datetime or finite epoch seconds")


def _from_epoch(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, tz=timezone.utc)


def _is_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
    )


def _check_width(width_s: object) -> None:
    if isinstance(width_s, bool) or not isinstance(width_s, int) or width_s <= 0:
        raise ValueError("width_s must be a positive integer")
