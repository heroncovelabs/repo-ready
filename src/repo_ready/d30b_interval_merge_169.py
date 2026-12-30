"""Merge, intersect and subtract half-open UTC timestamp intervals.

An :class:`Interval` covers ``[start, end)``: ``start`` is included and
``end`` is not, so ``[10:00, 11:00)`` and ``[11:00, 12:00)`` touch without
overlapping and merge into ``[10:00, 12:00)``.  Both bounds must be
timezone-aware datetimes at UTC offset zero and ``start`` must be strictly
before ``end``; empty intervals are rejected rather than silently dropped.

:func:`merge` returns a :class:`MergeResult` with the sorted, coalesced
intervals, the exact gaps between them and the total covered duration.
:func:`intersect` and :func:`subtract` combine two interval collections, and
:func:`find_gaps` reports uncovered time, optionally within a bounding window.
Every result is sorted by ``(start, end)`` regardless of input order.

Records such as ``{"start": "2024-01-01T00:00:00Z", "end": "..."}`` are
converted with :func:`interval_from_record`; timestamps are parsed by
:func:`parse_timestamp`, which accepts only ``YYYY-MM-DDTHH:MM:SS[.ffffff]``
followed by ``Z`` or ``+00:00``.  Invalid input raises :class:`IntervalError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_ZERO = timedelta(0)
_RECORD_KEYS = frozenset({"start", "end"})
_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"T([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]{1,6}))?"
    r"(?:Z|\+00:00)"
)


class IntervalError(ValueError):
    """Raised for malformed timestamps, intervals or records."""


def _require_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{name} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{name} must be timezone-aware (UTC)")
    if offset != _ZERO:
        raise IntervalError(f"{name} must be in UTC, got offset {offset}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise IntervalError(f"start must be before end: {start.isoformat()} >= {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeResult:
    """Coalesced intervals, the gaps between them and the covered duration."""

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta

    @property
    def span(self) -> Interval | None:
        """The interval from the earliest start to the latest end, if any."""
        if not self.intervals:
            return None
        return Interval(self.intervals[0].start, self.intervals[-1].end)


def parse_timestamp(text: str) -> datetime:
    """Parse a strict ISO 8601 UTC timestamp into an aware datetime."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"invalid UTC timestamp: {text!r}")
    year, month, day, hour, minute, second, fraction = match.groups()
    microsecond = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return datetime(
            int(year),
            int(month),
            int(day),
            int(hour),
            int(minute),
            int(second),
            microsecond,
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise IntervalError(f"invalid UTC timestamp: {text!r} ({exc})") from None


def interval_from_record(record: Mapping[str, object]) -> Interval:
    """Build an interval from a mapping with exactly ``start`` and ``end``.

    Values may be timestamp strings (see :func:`parse_timestamp`) or aware
    UTC datetimes.
    """
    if not isinstance(record, Mapping):
        raise IntervalError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(map(repr, keys - _RECORD_KEYS))
        raise IntervalError(f"record keys must be exactly start and end (missing={missing}, extra={extra})")
    bounds = []
    for name in ("start", "end"):
        value = record[name]
        bounds.append(parse_timestamp(value) if isinstance(value, str) else _require_utc(value, name))
    return Interval(bounds[0], bounds[1])


def _validated(intervals: Iterable[Interval], name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)) or not isinstance(intervals, Iterable):
        raise IntervalError(f"{name} must be an iterable of Interval")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(f"{name}[{index}] must be an Interval, got {type(item).__name__}")
    return items


def _coalesce(intervals: Iterable[Interval], name: str = "intervals") -> tuple[Interval, ...]:
    merged: list[Interval] = []
    for item in sorted(_validated(intervals, name)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def _gaps_between(merged: tuple[Interval, ...]) -> tuple[Interval, ...]:
    return tuple(Interval(left.end, right.start) for left, right in zip(merged, merged[1:]))


def _total(merged: Iterable[Interval]) -> timedelta:
    return sum((item.duration for item in merged), _ZERO)


def merge(intervals: Iterable[Interval]) -> MergeResult:
    """Coalesce overlapping or touching intervals and report the gaps."""
    merged = _coalesce(intervals)
    return MergeResult(intervals=merged, gaps=_gaps_between(merged), total=_total(merged))


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the duration covered by the union of ``intervals``."""
    return _total(_coalesce(intervals))


def find_gaps(intervals: Iterable[Interval], window: Interval | None = None) -> tuple[Interval, ...]:
    """Return the uncovered time between intervals.

    Without ``window`` only the gaps between the merged intervals are
    reported.  With ``window`` the result is every part of the window not
    covered by ``intervals``, including leading and trailing gaps.
    """
    if window is None:
        return _gaps_between(_coalesce(intervals))
    if not isinstance(window, Interval):
        raise IntervalError(f"window must be an Interval, got {type(window).__name__}")
    return subtract([window], intervals)


def intersect(left: Iterable[Interval], right: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``."""
    a = _coalesce(left, "left")
    b = _coalesce(right, "right")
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


def subtract(left: Iterable[Interval], right: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the time covered by ``left`` but not by ``right``."""
    removals = _coalesce(right, "right")
    result: list[Interval] = []
    j = 0
    for item in _coalesce(left, "left"):
        cursor = item.start
        while j < len(removals) and removals[j].end <= cursor:
            j += 1
        k = j
        while k < len(removals) and removals[k].start < item.end:
            if removals[k].start > cursor:
                result.append(Interval(cursor, removals[k].start))
            cursor = max(cursor, removals[k].end)
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)
