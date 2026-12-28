"""Merge, intersect and subtract half-open UTC timestamp intervals.

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[a, b)`` and ``[b, c)`` are adjacent and do not overlap.
Both bounds must be timezone-aware datetimes in UTC (any ``tzinfo`` whose
offset is zero is accepted and normalised to :data:`datetime.timezone.utc`),
and ``start`` must be strictly before ``end``.

Functions return lists of intervals that are sorted by start, pairwise
disjoint and non-adjacent (merged), so identical input always yields identical
output.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]

_ZERO = timedelta(0)


def _check_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{name} must be timezone-aware (got a naive datetime)")
    if offset != _ZERO:
        raise ValueError(f"{name} must be in UTC (offset {offset} given)")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _check_utc(self.start, "start")
        end = _check_utc(self.end, "end")
        if start >= end:
            raise ValueError(f"start must be before end (got {start.isoformat()} >= {end.isoformat()})")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval, always positive."""
        return self.end - self.start


def _as_list(intervals: Iterable[Interval], name: str) -> list[Interval]:
    if isinstance(intervals, Interval):
        raise TypeError(f"{name} must be an iterable of Interval, not a single Interval")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, not {type(item).__name__}"
            )
    return items


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-adjacent intervals.

    Overlapping and touching intervals (``end == next.start``) are combined.
    An empty input gives an empty list.
    """
    items = sorted(_as_list(intervals, "intervals"), key=lambda iv: (iv.start, iv.end))
    merged: list[Interval] = []
    for iv in items:
        if merged and iv.start <= merged[-1].end:
            if iv.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, iv.end)
        else:
            merged.append(iv)
    return merged


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> list[Interval]:
    """Return the parts covered by both ``first`` and ``second``."""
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
    minuend: Iterable[Interval], subtrahend: Iterable[Interval]
) -> list[Interval]:
    """Return the parts of ``minuend`` that are not covered by ``subtrahend``."""
    keep = merge_intervals(minuend)
    cut = merge_intervals(subtrahend)
    result: list[Interval] = []
    for iv in keep:
        cursor = iv.start
        for hole in cut:
            if hole.end <= cursor:
                continue
            if hole.start >= iv.end:
                break
            if hole.start > cursor:
                result.append(Interval(cursor, hole.start))
            cursor = max(cursor, hole.end)
            if cursor >= iv.end:
                break
        if cursor < iv.end:
            result.append(Interval(cursor, iv.end))
    return result


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> list[Interval]:
    """Return the uncovered gaps in ``intervals``.

    With ``window`` None, gaps are the spans between consecutive merged
    intervals.  With a ``window``, gaps are the parts of the window that no
    interval covers, so leading and trailing gaps are included.
    """
    merged = merge_intervals(intervals)
    if window is not None:
        if not isinstance(window, Interval):
            raise TypeError(f"window must be an Interval or None, not {type(window).__name__}")
        return subtract_intervals([window], merged)
    return [
        Interval(earlier.end, later.start)
        for earlier, later in zip(merged, merged[1:])
    ]


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total time covered by ``intervals``, counting overlaps once."""
    return sum((iv.duration for iv in merge_intervals(intervals)), _ZERO)
