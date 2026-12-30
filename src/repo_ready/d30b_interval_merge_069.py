"""Half-open UTC interval utilities (variant d30b-069).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[a, b)`` and ``[b, c)`` touch but do not overlap.  Both
bounds must be timezone-aware :class:`datetime.datetime` values; they are
normalised to UTC.  ``start`` must be strictly earlier than ``end``.

Functions:

* :func:`merge_intervals` - coalesce overlapping and touching intervals.
* :func:`intersect_intervals` - parts covered by both inputs.
* :func:`subtract_intervals` - parts of the first input not covered by the second.
* :func:`find_gaps` - parts of a window not covered by any interval.
* :func:`total_duration` - summed length of the merged coverage.

All results are sorted by start time and contain no overlapping or touching
intervals.  Wrong types raise :class:`TypeError`; well-typed but invalid values
(naive datetimes, empty or reversed intervals) raise :class:`ValueError`.
Error messages never echo the offending input values.  Only the standard
library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]


def _to_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime instance")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if not start < end:
            raise ValueError("interval start must be strictly before end")
        # Normalise to UTC so equal instants compare and hash identically.
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


def _validated(intervals: object, name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, bytearray)) or not isinstance(
        intervals, Iterable
    ):
        raise TypeError(f"{name} must be an iterable of Interval")
    result: list[Interval] = []
    for item in intervals:
        if not isinstance(item, Interval):
            raise TypeError(f"{name} must contain only Interval instances")
        result.append(item)
    return result


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the minimal sorted tuple of intervals covering the same instants."""
    items = sorted(_validated(intervals, "intervals"), key=lambda i: (i.start, i.end))
    merged: list[Interval] = []
    for item in items:
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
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
    return tuple(result)


def subtract_intervals(
    base: Iterable[Interval], removed: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants covered by ``base`` but not by ``removed``."""
    a = merge_intervals(base)
    b = merge_intervals(removed)
    result: list[Interval] = []
    j = 0
    for item in a:
        cursor = item.start
        # Skip removed intervals that end before this base interval begins.
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < item.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            if cursor >= item.end:
                break
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> tuple[Interval, ...]:
    """Return the parts of ``window`` not covered by any of ``intervals``."""
    if not isinstance(window, Interval):
        raise TypeError("window must be an Interval")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total length of the merged coverage (overlaps counted once)."""
    return sum((i.duration for i in merge_intervals(intervals)), timedelta())
