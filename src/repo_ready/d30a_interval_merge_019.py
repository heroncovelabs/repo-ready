"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d30a-019).

Pure standard library.  An :class:`Interval` covers ``[start, end)``: it
includes ``start`` and excludes ``end``, so ``[09:00, 10:00)`` and
``[10:00, 11:00)`` touch without overlapping and merge into one interval.

Records are parsed strictly by :func:`parse_interval`:

- a mapping with exactly the keys ``start`` and ``end``;
- each value a timezone-aware UTC :class:`~datetime.datetime` or an ISO 8601
  string ``YYYY-MM-DDTHH:MM:SS[.ffffff]`` followed by ``Z`` or ``+00:00``;
- ``start`` strictly before ``end`` (empty intervals are refused).

Every malformed value raises :class:`IntervalError`, a :class:`ValueError`.
All results are sorted by start, so the output does not depend on input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "MergeResult",
    "format_timestamp",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "parse_intervals",
    "parse_timestamp",
    "subtract_intervals",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]{1,6}))?(?:Z|\+00:00)"
)

_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised for malformed timestamps, intervals or records."""


def parse_timestamp(text: str) -> datetime:
    """Parse a strict ISO 8601 UTC timestamp into an aware ``datetime``."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {text!r}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"timestamp is not ISO 8601 UTC: {text!r}")
    year, month, day, hour, minute, second, fraction = match.groups()
    micros = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second), micros, tzinfo=timezone.utc
        )
    except ValueError:
        raise IntervalError(f"timestamp is out of range: {text!r}") from None


def format_timestamp(moment: datetime) -> str:
    """Render a UTC ``datetime`` as ISO 8601 with a ``Z`` suffix."""
    return _as_utc(moment, "timestamp").isoformat().replace("+00:00", "Z")


def _as_utc(value: object, field: str) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime or ISO string, got {value!r}")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise IntervalError(f"{field} must be timezone-aware UTC, got {value!r}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _as_utc(self.start, "start")
        end = _as_utc(self.end, "end")
        if start >= end:
            raise IntervalError(f"start must be before end, got [{start.isoformat()}, {end.isoformat()})")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    def to_record(self) -> dict[str, str]:
        return {"start": format_timestamp(self.start), "end": format_timestamp(self.end)}


@dataclass(frozen=True)
class MergeResult:
    """Merged intervals, the gaps between them, and duration totals."""

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta
    gap_total: timedelta

    @property
    def span(self) -> Interval | None:
        """The interval from the first start to the last end, if any."""
        if not self.intervals:
            return None
        return Interval(self.intervals[0].start, self.intervals[-1].end)


def parse_interval(record: object) -> Interval:
    """Build an :class:`Interval` from a ``{"start": ..., "end": ...}`` mapping."""
    if isinstance(record, Interval):
        return record
    if not isinstance(record, Mapping):
        raise IntervalError(f"interval record must be a mapping, got {record!r}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys, key=str)
        extra = sorted(keys - _RECORD_KEYS, key=str)
        raise IntervalError(f"interval record keys must be start and end (missing {missing}, unexpected {extra})")
    return Interval(record["start"], record["end"])


def parse_intervals(records: Iterable[object]) -> list[Interval]:
    """Parse every record, reporting the index of the first malformed one."""
    if isinstance(records, (str, bytes, Mapping)):
        raise IntervalError("records must be an iterable of interval records")
    intervals = []
    for index, record in enumerate(records):
        try:
            intervals.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"record {index}: {exc}") from None
    return intervals


def _union(intervals: Iterable[Interval | Mapping[str, object]]) -> list[Interval]:
    merged: list[Interval] = []
    for interval in sorted(parse_intervals(intervals)):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return merged


def merge_intervals(intervals: Iterable[Interval | Mapping[str, object]]) -> MergeResult:
    """Merge overlapping or touching intervals and report the gaps between them."""
    merged = _union(intervals)
    gaps = tuple(Interval(left.end, right.start) for left, right in zip(merged, merged[1:]))
    return MergeResult(
        intervals=tuple(merged),
        gaps=gaps,
        total=sum((i.duration for i in merged), timedelta(0)),
        gap_total=sum((g.duration for g in gaps), timedelta(0)),
    )


def total_duration(intervals: Iterable[Interval | Mapping[str, object]]) -> timedelta:
    """Length of the union of ``intervals``; overlaps are counted once."""
    return merge_intervals(intervals).total


def intersect_intervals(
    left: Iterable[Interval | Mapping[str, object]],
    right: Iterable[Interval | Mapping[str, object]],
) -> tuple[Interval, ...]:
    """Return the instants covered by both ``left`` and ``right``, merged."""
    a, b = _union(left), _union(right)
    result: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i].start, b[j].start)
        end = min(a[i].end, b[j].end)
        if start < end:
            result.append(Interval(start, end))
        if a[i].end < b[j].end:
            i += 1
        else:
            j += 1
    return tuple(result)


def subtract_intervals(
    base: Iterable[Interval | Mapping[str, object]],
    removed: Iterable[Interval | Mapping[str, object]],
) -> tuple[Interval, ...]:
    """Return the instants covered by ``base`` but not by ``removed``, merged."""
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
