"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: it
includes ``start`` and excludes ``end``, so ``[a, b)`` and ``[b, c)`` touch
without overlapping and merge into ``[a, c)``.

Interval records may be given as :class:`Interval` instances, as
``(start, end)`` pairs, or as mappings with ``start`` and ``end`` keys.  Each
bound is a timezone-aware :class:`~datetime.datetime` with a zero UTC offset
or an ISO-8601 string such as ``"2026-01-01T00:00:00Z"``.  Naive or non-UTC
timestamps, empty or reversed intervals and any other malformed record raise
:class:`IntervalError`.

Every function returns intervals sorted by start and non-overlapping, so the
output does not depend on the input order.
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
    """Raised for malformed interval records or timestamps."""


def _parse_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise IntervalError(f"{field}: invalid ISO-8601 timestamp {value!r}") from exc
    if not isinstance(value, datetime):
        raise IntervalError(f"{field}: expected datetime or ISO-8601 string, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{field}: timestamp must be timezone-aware UTC")
    if offset != timedelta(0):
        raise IntervalError(f"{field}: timestamp must be UTC, got offset {offset}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _parse_timestamp(self.start, "start")
        end = _parse_timestamp(self.end, "end")
        if start >= end:
            raise IntervalError(f"start {start.isoformat()} must be before end {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeResult:
    """Merged intervals, the gaps between them, and their total durations."""

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta


def coerce_interval(record: object) -> Interval:
    """Build an :class:`Interval` from an instance, pair or mapping record."""
    if isinstance(record, Interval):
        return record
    if isinstance(record, Mapping):
        missing = [key for key in ("start", "end") if key not in record]
        if missing:
            raise IntervalError(f"interval mapping is missing {', '.join(missing)}")
        return Interval(record["start"], record["end"])
    if isinstance(record, (tuple, list)):
        if len(record) != 2:
            raise IntervalError(f"interval pair must have 2 items, got {len(record)}")
        return Interval(record[0], record[1])
    raise IntervalError(f"unsupported interval record type {type(record).__name__}")


def _coerce_all(records: Iterable[object]) -> list[Interval]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise IntervalError(f"expected an iterable of interval records, got {type(records).__name__}")
    return sorted(coerce_interval(record) for record in records)


def _union(records: Iterable[object]) -> list[Interval]:
    merged: list[Interval] = []
    for interval in _coerce_all(records):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return merged


def _total(intervals: Iterable[Interval]) -> timedelta:
    return sum((interval.duration for interval in intervals), timedelta(0))


def merge_intervals(records: Iterable[object]) -> MergeResult:
    """Merge overlapping or touching intervals and report the gaps between them."""
    merged = _union(records)
    gaps = tuple(Interval(left.end, right.start) for left, right in zip(merged, merged[1:]))
    return MergeResult(
        intervals=tuple(merged),
        gaps=gaps,
        covered=_total(merged),
        gap_total=_total(gaps),
    )


def total_duration(records: Iterable[object]) -> timedelta:
    """Return the time covered by the union of the intervals."""
    return _total(_union(records))


def intersect_intervals(left: Iterable[object], right: Iterable[object]) -> tuple[Interval, ...]:
    """Return the time covered by both interval sets."""
    a, b = _union(left), _union(right)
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
    cuts = _union(removed)
    result: list[Interval] = []
    for interval in _union(base):
        cursor = interval.start
        for cut in cuts:
            if cut.end <= cursor:
                continue
            if cut.start >= interval.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return tuple(result)
