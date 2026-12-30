"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d30a-179).

Pure standard library.  An :class:`Interval` covers ``[start, end)``: it
contains ``start`` but not ``end``, so ``[a, b)`` and ``[b, c)`` touch without
overlapping and merge into ``[a, c)`` with no gap between them.

Inputs are iterables of :class:`Interval` objects or record mappings with
exactly the keys ``start`` and ``end``.  Each value is a timezone-aware UTC
:class:`~datetime.datetime` or an ISO 8601 string of the form
``YYYY-MM-DDTHH:MM:SS[.ffffff]`` followed by ``Z`` or ``+00:00``.  Naive or
non-UTC timestamps, empty or inverted intervals, unknown keys and any other
malformed record raise :class:`ValueError`.

Every result is a tuple of disjoint, non-touching intervals sorted by start,
so the output does not depend on input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalInput",
    "MergeResult",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "parse_timestamp",
    "subtract_intervals",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?(?:Z|\+00:00)",
    re.ASCII,
)
_RECORD_KEYS = frozenset({"start", "end"})
_ZERO = timedelta(0)


def _as_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() != _ZERO:
        raise ValueError(f"{field} must be a timezone-aware UTC datetime: {value!r}")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _as_utc(self.start, "start")
        end = _as_utc(self.end, "end")
        if start >= end:
            raise ValueError(f"interval start must be before end: {start.isoformat()} >= {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


IntervalInput = Interval | Mapping[str, object]


@dataclass(frozen=True)
class MergeResult:
    """Merged coverage, the gaps between covered spans and their totals."""

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta


def parse_timestamp(value: object, field: str = "timestamp") -> datetime:
    """Return ``value`` as a UTC datetime, parsing strict ISO 8601 strings."""
    if isinstance(value, str):
        match = _TIMESTAMP_RE.fullmatch(value)
        if match is None:
            raise ValueError(f"{field} is not an ISO 8601 UTC timestamp: {value!r}")
        year, month, day, hour, minute, second, fraction = match.groups()
        try:
            return datetime(
                int(year),
                int(month),
                int(day),
                int(hour),
                int(minute),
                int(second),
                int((fraction or "0").ljust(6, "0")),
                tzinfo=timezone.utc,
            )
        except ValueError as exc:
            raise ValueError(f"{field} is out of range: {value!r}") from exc
    return _as_utc(value, field)


def parse_interval(record: IntervalInput) -> Interval:
    """Validate one :class:`Interval` or ``{"start": ..., "end": ...}`` record."""
    if isinstance(record, Interval):
        return record
    if not isinstance(record, Mapping):
        raise ValueError(f"interval record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(map(repr, keys - _RECORD_KEYS))
        raise ValueError(f"interval record keys invalid: missing={missing} unexpected={extra}")
    return Interval(parse_timestamp(record["start"], "start"), parse_timestamp(record["end"], "end"))


def _normalize(records: Iterable[IntervalInput]) -> tuple[Interval, ...]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise ValueError("intervals must be an iterable of interval records")
    merged: list[Interval] = []
    for interval in sorted(parse_interval(record) for record in records):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return tuple(merged)


def total_duration(intervals: Iterable[IntervalInput]) -> timedelta:
    """Return the total time covered, counting overlaps once."""
    return sum((interval.duration for interval in _normalize(intervals)), _ZERO)


def merge_intervals(intervals: Iterable[IntervalInput]) -> MergeResult:
    """Merge overlapping or touching intervals and report the gaps between them."""
    merged = _normalize(intervals)
    gaps = tuple(Interval(left.end, right.start) for left, right in zip(merged, merged[1:]))
    return MergeResult(
        intervals=merged,
        gaps=gaps,
        covered=sum((interval.duration for interval in merged), _ZERO),
        uncovered=sum((gap.duration for gap in gaps), _ZERO),
    )


def intersect_intervals(
    left: Iterable[IntervalInput], right: Iterable[IntervalInput]
) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``."""
    a, b = _normalize(left), _normalize(right)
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


def subtract_intervals(
    base: Iterable[IntervalInput], removed: Iterable[IntervalInput]
) -> tuple[Interval, ...]:
    """Return the time covered by ``base`` but not by ``removed``."""
    cuts = _normalize(removed)
    result: list[Interval] = []
    j = 0
    for interval in _normalize(base):
        start = interval.start
        while j < len(cuts) and cuts[j].end <= start:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < interval.end:
            if cuts[k].start > start:
                result.append(Interval(start, cuts[k].start))
            start = max(start, cuts[k].end)
            k += 1
        if start < interval.end:
            result.append(Interval(start, interval.end))
    return tuple(result)
