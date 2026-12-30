"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: it
includes ``start`` and excludes ``end``, so ``[09:00, 10:00)`` and
``[10:00, 11:00)`` touch without overlapping and merge into one interval.

Interval records may be given as:

- an :class:`Interval`;
- a mapping with exactly the keys ``start`` and ``end``;
- a two-item ``tuple`` or ``list`` of ``(start, end)``.

Each endpoint is either a timezone-aware :class:`~datetime.datetime` whose
UTC offset is zero, or a string ``YYYY-MM-DDTHH:MM:SS[.ffffff]`` followed by
``Z`` or ``+00:00``.  Every interval must have ``start < end``.  Anything
else raises :class:`ValueError`.

All results are sorted by start time, so the output does not depend on the
order of the input records.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "MergeResult",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "parse_timestamp",
    "subtract_intervals",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,6}))?"
    r"(?:Z|\+00:00)"
)

_RECORD_KEYS = frozenset({"start", "end"})


def _require_utc(moment: datetime) -> datetime:
    offset = moment.utcoffset()
    if offset is None:
        raise ValueError(f"timestamp must be timezone-aware: {moment!r}")
    if offset != timedelta(0):
        raise ValueError(f"timestamp must be in UTC: {moment!r}")
    return moment.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = getattr(self, name)
            if not isinstance(value, datetime):
                raise ValueError(f"interval {name} must be a datetime, got {type(value).__name__}")
            object.__setattr__(self, name, _require_utc(value))
        if self.start >= self.end:
            raise ValueError(f"interval start must be before end: {self.start.isoformat()} >= {self.end.isoformat()}")

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeResult:
    """Merged intervals, the gaps between them and their duration totals."""

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta
    gap_total: timedelta


def parse_timestamp(value: str | datetime) -> datetime:
    """Return ``value`` as a UTC datetime, rejecting anything malformed."""
    if isinstance(value, datetime):
        return _require_utc(value)
    if not isinstance(value, str):
        raise ValueError(f"timestamp must be a string or datetime, got {type(value).__name__}")
    match = _TIMESTAMP_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"malformed UTC timestamp: {value!r}")
    year, month, day, hour, minute, second, fraction = match.groups()
    try:
        return datetime(
            int(year),
            int(month),
            int(day),
            int(hour),
            int(minute),
            int(second),
            int((fraction or "").ljust(6, "0")),
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise ValueError(f"invalid UTC timestamp {value!r}: {exc}") from None


def parse_interval(record: object) -> Interval:
    """Build an :class:`Interval` from one supported record form."""
    if isinstance(record, Interval):
        return record
    if isinstance(record, Mapping):
        if set(record) != _RECORD_KEYS:
            raise ValueError(f"interval mapping must have exactly the keys 'start' and 'end': {record!r}")
        start, end = record["start"], record["end"]
    elif isinstance(record, (tuple, list)):
        if len(record) != 2:
            raise ValueError(f"interval sequence must have exactly two items: {record!r}")
        start, end = record
    else:
        raise ValueError(f"unsupported interval record: {record!r}")
    return Interval(parse_timestamp(start), parse_timestamp(end))


def _parse_all(records: Iterable[object]) -> list[Interval]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise ValueError("intervals must be an iterable of interval records")
    return sorted(parse_interval(record) for record in records)


def _merge_sorted(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for interval in intervals:
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return merged


def _gaps_between(merged: list[Interval]) -> list[Interval]:
    return [Interval(left.end, right.start) for left, right in zip(merged, merged[1:])]


def total_duration(records: Iterable[object]) -> timedelta:
    """Return the time covered by ``records``, counting overlaps once."""
    return sum((i.duration for i in _merge_sorted(_parse_all(records))), timedelta(0))


def find_gaps(records: Iterable[object]) -> list[Interval]:
    """Return the uncovered intervals between the first start and last end."""
    return _gaps_between(_merge_sorted(_parse_all(records)))


def merge_intervals(records: Iterable[object]) -> MergeResult:
    """Merge overlapping or touching intervals and report the gaps between them."""
    merged = _merge_sorted(_parse_all(records))
    gaps = _gaps_between(merged)
    return MergeResult(
        intervals=tuple(merged),
        gaps=tuple(gaps),
        total=sum((i.duration for i in merged), timedelta(0)),
        gap_total=sum((g.duration for g in gaps), timedelta(0)),
    )


def intersect_intervals(left: Iterable[object], right: Iterable[object]) -> list[Interval]:
    """Return the time covered by both ``left`` and ``right``."""
    a = _merge_sorted(_parse_all(left))
    b = _merge_sorted(_parse_all(right))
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
    return result


def subtract_intervals(base: Iterable[object], removed: Iterable[object]) -> list[Interval]:
    """Return the time covered by ``base`` but not by ``removed``."""
    cuts = _merge_sorted(_parse_all(removed))
    result: list[Interval] = []
    j = 0
    for interval in _merge_sorted(_parse_all(base)):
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
    return result
