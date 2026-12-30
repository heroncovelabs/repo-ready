"""Merge, intersect, and subtract half-open UTC timestamp intervals (variant d30a-149).

Intervals are half-open ``[start, end)`` ranges of timezone-aware UTC
datetimes. Every operation returns intervals sorted by start time, merged so
that no two results overlap or touch, which keeps output deterministic
regardless of input order. Stdlib only.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "MergeReport",
    "gaps",
    "intersect",
    "interval_from_record",
    "merge",
    "parse_timestamp",
    "subtract",
    "summarize",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"T(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]{1,6}))?Z"
)
_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised when an interval, timestamp, or record is malformed."""


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{field} must be timezone-aware")
    if offset != timedelta(0):
        raise IntervalError(f"{field} must be in UTC, got offset {offset}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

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
class MergeReport:
    """Merged coverage of a set of intervals with the gaps between them."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta


def parse_timestamp(text: str) -> datetime:
    """Parse a strict ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z`` timestamp into a UTC datetime."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"invalid UTC timestamp: {text!r}")
    fraction = match["fraction"] or ""
    try:
        return datetime(
            int(match["year"]),
            int(match["month"]),
            int(match["day"]),
            int(match["hour"]),
            int(match["minute"]),
            int(match["second"]),
            int(fraction.ljust(6, "0")),
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise IntervalError(f"invalid UTC timestamp: {text!r} ({exc})") from None


def _coerce_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    return _require_utc(value, field)


def interval_from_record(record: Mapping[str, object]) -> Interval:
    """Build an interval from a mapping with exactly ``start`` and ``end`` keys.

    Values may be UTC datetimes or strict timestamp strings.
    """
    if not isinstance(record, Mapping):
        raise IntervalError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys, key=str)
        extra = sorted(keys - _RECORD_KEYS, key=str)
        raise IntervalError(f"record keys must be exactly start and end (missing={missing}, extra={extra})")
    return Interval(
        _coerce_timestamp(record["start"], "start"),
        _coerce_timestamp(record["end"], "end"),
    )


def _validated(intervals: Iterable[Interval]) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)) or not isinstance(intervals, Iterable):
        raise IntervalError(f"intervals must be an iterable of Interval, got {type(intervals).__name__}")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(f"item {index} must be an Interval, got {type(item).__name__}")
    return items


def merge(intervals: Iterable[Interval]) -> list[Interval]:
    """Union the intervals, coalescing ones that overlap or touch."""
    merged: list[Interval] = []
    for item in sorted(_validated(intervals)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def gaps(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the uncovered spans between the first start and the last end."""
    merged = merge(intervals)
    return [Interval(left.end, right.start) for left, right in zip(merged, merged[1:])]


def intersect(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Return the spans covered by both ``left`` and ``right``."""
    a, b = merge(left), merge(right)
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


def subtract(base: Iterable[Interval], removed: Iterable[Interval]) -> list[Interval]:
    """Return the spans covered by ``base`` but not by ``removed``."""
    cuts = merge(removed)
    result: list[Interval] = []
    j = 0
    for item in merge(base):
        cursor = item.start
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < item.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return result


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total time covered, counting overlaps once."""
    return sum((item.duration for item in merge(intervals)), timedelta(0))


def summarize(intervals: Iterable[Interval]) -> MergeReport:
    """Merge the intervals and report gaps plus covered and uncovered totals."""
    merged = merge(intervals)
    holes = [Interval(left.end, right.start) for left, right in zip(merged, merged[1:])]
    return MergeReport(
        merged=tuple(merged),
        gaps=tuple(holes),
        covered=sum((item.duration for item in merged), timedelta(0)),
        uncovered=sum((item.duration for item in holes), timedelta(0)),
    )
