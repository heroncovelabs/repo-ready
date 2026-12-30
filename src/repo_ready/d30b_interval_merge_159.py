"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: the start
instant is included and the end instant is excluded, so ``[a, b)`` and
``[b, c)`` touch but do not overlap.

Every timestamp must be a timezone-aware :class:`datetime.datetime`; it is
normalised to UTC.  Naive datetimes, non-datetime values and empty or reversed
intervals (``start >= end``) are rejected:

- wrong types raise :class:`TypeError`;
- wrong values (naive, reversed, empty, out of range) raise :class:`ValueError`.

Functions return lists of :class:`Interval` sorted by ``(start, end)`` with
overlapping and touching intervals combined, so results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "gaps_between",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]


def _to_utc(name: str, value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware (naive datetime given)")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is out of range for UTC: {exc}") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc("start", self.start)
        end = _to_utc("end", self.end)
        if start >= end:
            raise ValueError(f"interval must satisfy start < end, got {start} >= {end}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start


def _check_intervals(intervals: object, label: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Interval)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{label} must be an iterable of Interval objects")
    items = list(intervals)
    for item in items:
        if not isinstance(item, Interval):
            raise TypeError(
                f"{label} must contain only Interval objects, got {type(item).__name__}"
            )
    return items


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals."""
    items = sorted(_check_intervals(intervals, "intervals"))
    merged: list[Interval] = []
    for item in items:
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> list[Interval]:
    """Return the instants covered by both ``first`` and ``second``."""
    a = merge_intervals(first)
    b = merge_intervals(second)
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
    return result


def subtract_intervals(
    base: Iterable[Interval], remove: Iterable[Interval]
) -> list[Interval]:
    """Return the instants covered by ``base`` but not by ``remove``."""
    minuend = merge_intervals(base)
    subtrahend = merge_intervals(remove)
    result: list[Interval] = []
    for part in minuend:
        cursor = part.start
        for cut in subtrahend:
            if cut.end <= cursor:
                continue
            if cut.start >= part.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= part.end:
                break
        if cursor < part.end:
            result.append(Interval(cursor, part.end))
    return result


def gaps_between(intervals: Iterable[Interval], window: Interval) -> list[Interval]:
    """Return the parts of ``window`` not covered by any of ``intervals``."""
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval, not {type(window).__name__}")
    return subtract_intervals([window], intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total time covered by ``intervals``, counting overlaps once."""
    return sum((item.duration for item in merge_intervals(intervals)), timedelta(0))
