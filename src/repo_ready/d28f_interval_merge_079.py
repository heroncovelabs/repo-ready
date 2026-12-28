"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: the
start instant is included and the end instant is not, so ``[09:00, 10:00)``
and ``[10:00, 11:00)`` touch without overlapping and merge into one interval.

Records may be :class:`Interval` instances, mappings with ``start`` and
``end`` keys, or ``(start, end)`` pairs.  Each bound is a timezone-aware
:class:`~datetime.datetime` or an ISO 8601 string with an explicit offset
(``Z`` is accepted); bounds are normalised to UTC.  Naive timestamps, empty
or inverted intervals, and any other malformed record raise
:class:`IntervalError`.

Every function returns intervals merged and sorted by start, so the output
is deterministic regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "MergeResult",
    "coerce_interval",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]


class IntervalError(ValueError):
    """Raised when an interval record or timestamp is malformed."""


def _to_utc(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            raise IntervalError(f"{field} is not an ISO 8601 timestamp: {value!r}") from None
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime or ISO string, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise IntervalError(f"{field} must be timezone-aware: {value.isoformat()}")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open interval ``[start, end)`` in UTC."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise IntervalError(
                f"start must be before end: [{start.isoformat()}, {end.isoformat()})"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeResult:
    """Merged intervals, the gaps between them, and their totals."""

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta
    gap_total: timedelta


def coerce_interval(record: object) -> Interval:
    """Build an :class:`Interval` from an interval, mapping or pair."""
    if isinstance(record, Interval):
        return record
    if isinstance(record, Mapping):
        missing = [key for key in ("start", "end") if key not in record]
        if missing:
            raise IntervalError(f"interval record is missing {', '.join(missing)}")
        return Interval(record["start"], record["end"])
    if isinstance(record, tuple | list) and len(record) == 2:
        return Interval(record[0], record[1])
    raise IntervalError(
        f"interval record must be an Interval, mapping or (start, end) pair, got {record!r}"
    )


def _merge(records: Iterable[object]) -> list[Interval]:
    if not isinstance(records, Iterable) or isinstance(records, str | bytes | Mapping):
        raise IntervalError("intervals must be an iterable of records")
    merged: list[Interval] = []
    for interval in sorted(coerce_interval(record) for record in records):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return merged


def total_duration(records: Iterable[object]) -> timedelta:
    """Return the time covered by ``records``, counting overlaps once."""
    return sum((interval.duration for interval in _merge(records)), timedelta())


def merge_intervals(records: Iterable[object]) -> MergeResult:
    """Merge overlapping and touching intervals and report the gaps between them."""
    merged = _merge(records)
    gaps = tuple(Interval(left.end, right.start) for left, right in zip(merged, merged[1:]))
    return MergeResult(
        intervals=tuple(merged),
        gaps=gaps,
        total=sum((interval.duration for interval in merged), timedelta()),
        gap_total=sum((gap.duration for gap in gaps), timedelta()),
    )


def intersect_intervals(left: Iterable[object], right: Iterable[object]) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``."""
    a, b = _merge(left), _merge(right)
    result: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i].start, b[j].start)
        end = min(a[i].end, b[j].end)
        if start < end:
            result.append(Interval(start, end))
        if a[i].end <= b[j].end:
            i += 1
        else:
            j += 1
    return tuple(result)


def subtract_intervals(base: Iterable[object], removed: Iterable[object]) -> tuple[Interval, ...]:
    """Return the time covered by ``base`` but not by ``removed``."""
    cuts = _merge(removed)
    result: list[Interval] = []
    j = 0
    for interval in _merge(base):
        cursor = interval.start
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < interval.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return tuple(result)
