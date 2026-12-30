"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: the
start instant is included and the end instant is not, so ``[a, b)`` and
``[b, c)`` touch without overlapping and merge into ``[a, c)``.

Every operation accepts an iterable of records, each either an
:class:`Interval` or a mapping with exactly the keys ``start`` and ``end``
holding strict ISO 8601 UTC timestamps such as ``2024-01-31T23:59:59Z`` or
``2024-01-31T23:59:59.250+00:00``.  Results are :class:`IntervalReport`
values: the disjoint intervals sorted by start, the exact gaps between them
and the total covered duration.  Output never depends on input order.

Malformed input raises :class:`IntervalError` naming the offending record.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "IntervalReport",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "parse_timestamp",
    "subtract_intervals",
]

_TIMESTAMP_RE = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?(?:Z|\+00:00)",
    re.ASCII,
)
_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised for malformed timestamps, intervals or interval records."""


def _check_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise IntervalError(f"{field} must be timezone-aware UTC: {value.isoformat()}")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open interval ``[start, end)`` of UTC instants."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _check_utc(self.start, "start")
        end = _check_utc(self.end, "end")
        if start >= end:
            raise IntervalError(
                f"start must be before end: {start.isoformat()} >= {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class IntervalReport:
    """Disjoint intervals sorted by start, the gaps between them and their total."""

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta

    @property
    def gap_total(self) -> timedelta:
        return sum((gap.duration for gap in self.gaps), timedelta(0))


def parse_timestamp(text: str) -> datetime:
    """Parse a strict ISO 8601 UTC timestamp ending in ``Z`` or ``+00:00``."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"invalid UTC timestamp: {text!r}")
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
        raise IntervalError(f"invalid UTC timestamp: {text!r} ({exc})") from None


def parse_interval(record: Interval | Mapping[str, str]) -> Interval:
    """Return ``record`` as an :class:`Interval`, validating mapping records."""
    if isinstance(record, Interval):
        return record
    if not isinstance(record, Mapping):
        raise IntervalError(
            f"record must be an Interval or mapping, got {type(record).__name__}"
        )
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(map(repr, keys - _RECORD_KEYS))
        raise IntervalError(
            f"record keys must be start and end (missing {missing}, extra {extra})"
        )
    return Interval(parse_timestamp(record["start"]), parse_timestamp(record["end"]))


def _parse_all(records: Iterable[Interval | Mapping[str, str]]) -> list[Interval]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise IntervalError(
            f"records must be an iterable of records, got {type(records).__name__}"
        )
    intervals = []
    for index, record in enumerate(records):
        try:
            intervals.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"record {index}: {exc}") from None
    return intervals


def _union(intervals: Iterable[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for interval in sorted(intervals):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return merged


def _report(disjoint: list[Interval]) -> IntervalReport:
    gaps = tuple(
        Interval(before.end, after.start) for before, after in zip(disjoint, disjoint[1:])
    )
    total = sum((interval.duration for interval in disjoint), timedelta(0))
    return IntervalReport(tuple(disjoint), gaps, total)


def merge_intervals(records: Iterable[Interval | Mapping[str, str]]) -> IntervalReport:
    """Union overlapping and touching intervals."""
    return _report(_union(_parse_all(records)))


def intersect_intervals(
    left: Iterable[Interval | Mapping[str, str]],
    right: Iterable[Interval | Mapping[str, str]],
) -> IntervalReport:
    """Return the instants covered by both ``left`` and ``right``."""
    a = _union(_parse_all(left))
    b = _union(_parse_all(right))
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
    return _report(result)


def subtract_intervals(
    base: Iterable[Interval | Mapping[str, str]],
    remove: Iterable[Interval | Mapping[str, str]],
) -> IntervalReport:
    """Return the instants covered by ``base`` but not by ``remove``."""
    holes = _union(_parse_all(remove))
    result: list[Interval] = []
    for interval in _union(_parse_all(base)):
        cursor = interval.start
        for hole in holes:
            if hole.end <= cursor:
                continue
            if hole.start >= interval.end:
                break
            if hole.start > cursor:
                result.append(Interval(cursor, hole.start))
            cursor = max(cursor, hole.end)
            if cursor >= interval.end:
                break
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return _report(result)
