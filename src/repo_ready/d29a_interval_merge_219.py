"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d29a-219).

Pure standard library.  An :class:`Interval` is the half-open span
``[start, end)`` between two timezone-aware datetimes.  Both bounds are
normalised to UTC on construction, so intervals written with different
offsets compare exactly.

Public functions:

- :func:`merge_intervals`: union of intervals as sorted, disjoint spans.
  Overlapping and touching intervals (``end == next start``) are joined.
- :func:`intersect_intervals`: spans covered by both inputs.
- :func:`subtract_intervals`: spans covered by the first input but not the second.
- :func:`find_gaps`: spans inside a window that no interval covers.
- :func:`total_duration`: exact total covered time as a :class:`datetime.timedelta`.

Every result is a tuple of :class:`Interval` sorted by start.  Invalid input
raises :class:`TypeError` for a wrong type and :class:`ValueError` for a
wrong value (naive datetime, empty or reversed interval, out-of-range offset).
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
        raise TypeError(f"{field} must be a datetime, not {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} is out of range when converted to UTC") from exc


@dataclass(frozen=True, slots=True)
class Interval:
    """A half-open UTC span ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise ValueError("interval must satisfy start < end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start


def _coerce_all(intervals: object, field: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, bytearray)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{field} must be an iterable of Interval")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{field}[{index}] must be an Interval, not {type(item).__name__}"
            )
    return items


def _require_interval(value: object, field: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{field} must be an Interval, not {type(value).__name__}")
    return value


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching spans."""
    items = sorted(_coerce_all(intervals, "intervals"), key=lambda i: (i.start, i.end))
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
    """Return the spans covered by both ``first`` and ``second``."""
    a = merge_intervals(first)
    b = merge_intervals(second)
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
    minuend: Iterable[Interval], subtrahend: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the spans covered by ``minuend`` but not by ``subtrahend``."""
    a = merge_intervals(minuend)
    b = merge_intervals(subtrahend)
    result: list[Interval] = []
    j = 0
    for span in a:
        # Spans of b that end at or before this span's start cannot affect it,
        # and later spans of a start no earlier, so the pointer only moves forward.
        while j < len(b) and b[j].end <= span.start:
            j += 1
        cursor = span.start
        k = j
        while k < len(b) and b[k].start < span.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            k += 1
        if cursor < span.end:
            result.append(Interval(cursor, span.end))
    return tuple(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> tuple[Interval, ...]:
    """Return the parts of ``window`` that no interval in ``intervals`` covers."""
    _require_interval(window, "window")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the exact total time covered by ``intervals``, overlaps counted once."""
    total = timedelta(0)
    for span in merge_intervals(intervals):
        total += span.duration
    return total
