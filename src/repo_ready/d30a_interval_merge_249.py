"""Merge, intersect, and subtract half-open UTC timestamp intervals (variant d30a-249).

Every interval is half-open, ``[start, end)``, and both bounds must be
timezone-aware UTC datetimes.  Results are always returned merged and sorted
by start, so the output for a given input is deterministic regardless of the
order the intervals were supplied in.  Adjacent intervals (one ends exactly
where the next starts) are coalesced, because together they cover a
contiguous span with no gap.

Text timestamps must use the strict form ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z``.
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
    "gaps",
    "intersect",
    "merge",
    "parse_interval",
    "parse_timestamp",
    "subtract",
    "summarize",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,6}))?Z"
)
_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised when a timestamp, interval, or interval record is invalid."""


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{field} must be timezone-aware UTC, got naive datetime")
    if offset != timedelta(0):
        raise IntervalError(f"{field} must be UTC, got offset {offset}")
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
            raise IntervalError(
                f"start must be before end, got {start.isoformat()} >= {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class IntervalReport:
    """Merged coverage of a set of intervals with its internal gaps."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta


def parse_timestamp(text: str) -> datetime:
    """Parse a strict ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z`` timestamp."""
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


def _parse_bound(value: object, field: str) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    return _require_utc(value, field)


def parse_interval(record: Mapping[str, object]) -> Interval:
    """Build an interval from a ``{"start": ..., "end": ...}`` record.

    Bounds may be strict timestamp strings or UTC datetimes.  Records with
    missing or extra keys are rejected.
    """
    if not isinstance(record, Mapping):
        raise IntervalError(f"interval record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(map(repr, keys - _RECORD_KEYS))
        raise IntervalError(f"interval record keys invalid: missing={missing} extra={extra}")
    return Interval(_parse_bound(record["start"], "start"), _parse_bound(record["end"], "end"))


def _checked(intervals: Iterable[Interval]) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)) or not isinstance(intervals, Iterable):
        raise IntervalError(
            f"intervals must be an iterable of Interval, got {type(intervals).__name__}"
        )
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(
                f"intervals[{index}] must be an Interval, got {type(item).__name__}"
            )
    return items


def merge(intervals: Iterable[Interval]) -> list[Interval]:
    """Coalesce overlapping and adjacent intervals into a sorted disjoint list."""
    merged: list[Interval] = []
    for item in sorted(_checked(intervals)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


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


def subtract(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Return the spans covered by ``left`` but not by ``right``."""
    removals = merge(right)
    result: list[Interval] = []
    j = 0
    for item in merge(left):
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
    return result


def gaps(intervals: Iterable[Interval], within: Interval | None = None) -> list[Interval]:
    """Return the uncovered spans between intervals.

    Without ``within`` only gaps strictly between merged intervals are
    reported.  With ``within`` the gaps cover the whole window, including any
    uncovered lead-in and tail.
    """
    if within is None:
        merged = merge(intervals)
        return [Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])]
    if not isinstance(within, Interval):
        raise IntervalError(f"within must be an Interval, got {type(within).__name__}")
    return subtract([within], intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total time covered, counting overlapping spans once."""
    return sum((item.duration for item in merge(intervals)), timedelta(0))


def summarize(intervals: Iterable[Interval]) -> IntervalReport:
    """Merge intervals and report coverage and internal gaps."""
    merged = merge(intervals)
    internal_gaps = gaps(merged)
    return IntervalReport(
        merged=tuple(merged),
        gaps=tuple(internal_gaps),
        covered=total_duration(merged),
        uncovered=total_duration(internal_gaps),
    )
