"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d30a-049).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[09:00, 10:00)`` and ``[10:00, 11:00)`` touch without
overlapping and merge into ``[09:00, 11:00)``.  Both bounds must be
timezone-aware datetimes with a zero UTC offset and ``start`` must be strictly
before ``end``; empty or reversed intervals are rejected.

Records can be parsed from mappings with exactly the keys ``start`` and
``end``, whose values are UTC datetimes or strict ISO 8601 strings such as
``2024-01-01T09:00:00Z``, ``2024-01-01T09:00:00.250Z`` or
``2024-01-01T09:00:00+00:00``.

Every operation returns intervals sorted by ``(start, end)`` and coalesced, so
results are independent of input ordering.  Durations are exact
:class:`datetime.timedelta` values.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

_ZERO = timedelta(0)
_RECORD_KEYS = frozenset({"start", "end"})
_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"T([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]{1,6}))?"
    r"(?:Z|\+00:00)"
)


class IntervalError(ValueError):
    """Raised when an interval, timestamp or record is malformed."""


def _require_utc(value: Any, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{field} must be timezone-aware")
    if offset != _ZERO:
        raise IntervalError(f"{field} must be in UTC")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise IntervalError("start must be before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Exact length of the interval."""
        return self.end - self.start


@dataclass(frozen=True)
class IntervalReport:
    """Summary of a set of intervals after merging."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta
    gap_total: timedelta
    span: Interval | None


def parse_timestamp(value: str) -> datetime:
    """Parse a strict ISO 8601 UTC timestamp string into an aware datetime."""
    if not isinstance(value, str):
        raise IntervalError("timestamp must be a string")
    match = _TIMESTAMP_RE.fullmatch(value)
    if match is None:
        raise IntervalError("timestamp must look like YYYY-MM-DDTHH:MM:SS[.ffffff]Z")
    year, month, day, hour, minute, second, fraction = match.groups()
    microsecond = int((fraction or "").ljust(6, "0"))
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
        raise IntervalError("timestamp is out of range") from exc


def _coerce_bound(value: Any, field: str) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    return _require_utc(value, field)


def parse_interval(record: Mapping[str, Any]) -> Interval:
    """Build an :class:`Interval` from a ``{"start": ..., "end": ...}`` mapping."""
    if not isinstance(record, Mapping):
        raise IntervalError("record must be a mapping")
    keys = set(record)
    if keys != _RECORD_KEYS:
        raise IntervalError("record must have exactly the keys 'start' and 'end'")
    start = _coerce_bound(record["start"], "start")
    end = _coerce_bound(record["end"], "end")
    return Interval(start, end)


def parse_intervals(records: Sequence[Mapping[str, Any]]) -> list[Interval]:
    """Parse a sequence of records, reporting the index of the first bad one."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise IntervalError("records must be a sequence of mappings")
    intervals = []
    for index, record in enumerate(records):
        try:
            intervals.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"record {index}: {exc}") from exc
    return intervals


def _checked(intervals: Iterable[Interval], name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping, Interval)) or not isinstance(
        intervals, Iterable
    ):
        raise IntervalError(f"{name} must be an iterable of Interval")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(f"{name}[{index}] must be an Interval")
    return items


def _merge_sorted(items: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for item in sorted(items):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge(intervals: Iterable[Interval]) -> list[Interval]:
    """Coalesce overlapping and touching intervals into a sorted disjoint list."""
    return _merge_sorted(_checked(intervals, "intervals"))


def intersect(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Return the time covered by both ``left`` and ``right``."""
    a = _merge_sorted(_checked(left, "left"))
    b = _merge_sorted(_checked(right, "right"))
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


def subtract(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Return the time covered by ``left`` but not by ``right``."""
    a = _merge_sorted(_checked(left, "left"))
    b = _merge_sorted(_checked(right, "right"))
    result: list[Interval] = []
    j = 0
    for item in a:
        while j < len(b) and b[j].end <= item.start:
            j += 1
        cursor = item.start
        k = j
        while k < len(b) and b[k].start < item.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return result


def gaps(intervals: Iterable[Interval], within: Interval | None = None) -> list[Interval]:
    """Report uncovered time.

    Without ``within`` the gaps are those between consecutive merged
    intervals.  With ``within`` they are the parts of that window not covered,
    including any leading and trailing gaps.
    """
    merged = merge(intervals)
    if within is not None:
        if not isinstance(within, Interval):
            raise IntervalError("within must be an Interval")
        return subtract([within], merged)
    return [
        Interval(previous.end, current.start)
        for previous, current in zip(merged, merged[1:])
    ]


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Exact duration of the union of ``intervals`` (overlaps counted once)."""
    return sum((item.duration for item in merge(intervals)), _ZERO)


def summarize(intervals: Iterable[Interval]) -> IntervalReport:
    """Merge ``intervals`` and report gaps, totals and the overall span."""
    merged = merge(intervals)
    between = gaps(merged)
    span = Interval(merged[0].start, merged[-1].end) if merged else None
    return IntervalReport(
        merged=tuple(merged),
        gaps=tuple(between),
        total=sum((item.duration for item in merged), _ZERO),
        gap_total=sum((item.duration for item in between), _ZERO),
        span=span,
    )
