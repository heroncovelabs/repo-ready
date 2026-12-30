"""Merge, intersect and subtract half-open UTC timestamp intervals.

An interval ``[start, end)`` is described by an ``Interval`` whose ``start`` and
``end`` are timezone-aware ``datetime`` objects.  Values are normalised to UTC.
``end`` must be strictly after ``start``.  A ``(start, end)`` tuple is accepted
wherever an interval is expected.

The public functions return new lists of ``Interval`` objects sorted by
``(start, end)``, so the output never depends on input ordering.  Malformed
values raise ``TypeError`` or ``ValueError``; error messages never echo the
input values.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]


@dataclass(frozen=True)
class Interval:
    """Half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if end <= start:
            raise ValueError("interval end must be after start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start


def _to_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"interval {field} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"interval {field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _coerce(item: object) -> Interval:
    if isinstance(item, Interval):
        return item
    if isinstance(item, tuple) and len(item) == 2:
        return Interval(item[0], item[1])
    raise TypeError("interval must be an Interval or a (start, end) tuple")


def _normalize(intervals: Iterable[Any]) -> list[Interval]:
    if isinstance(intervals, (str, bytes)) or not isinstance(intervals, Iterable):
        raise TypeError("intervals must be an iterable of intervals")
    return _merge_sorted([_coerce(item) for item in intervals])


def _merge_sorted(items: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for item in sorted(items, key=lambda iv: (iv.start, iv.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(Interval(item.start, item.end))
    return merged


def _intersect(first: list[Interval], second: list[Interval]) -> list[Interval]:
    result: list[Interval] = []
    i = j = 0
    while i < len(first) and j < len(second):
        start = max(first[i].start, second[j].start)
        end = min(first[i].end, second[j].end)
        if start < end:
            result.append(Interval(start, end))
        if first[i].end < second[j].end:
            i += 1
        else:
            j += 1
    return result


def _subtract(minuend: list[Interval], subtrahend: list[Interval]) -> list[Interval]:
    result: list[Interval] = []
    for piece in minuend:
        cursor = piece.start
        for cut in subtrahend:
            if cut.end <= cursor:
                continue
            if cut.start >= piece.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= piece.end:
                break
        if cursor < piece.end:
            result.append(Interval(cursor, piece.end))
    return result


def merge_intervals(intervals: Iterable[Any]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals.

    Touching intervals such as ``[a, b)`` and ``[b, c)`` are merged.
    """
    return _normalize(intervals)


def intersect_intervals(first: Iterable[Any], second: Iterable[Any]) -> list[Interval]:
    """Return the parts covered by both ``first`` and ``second``."""
    return _intersect(_normalize(first), _normalize(second))


def subtract_intervals(minuend: Iterable[Any], subtrahend: Iterable[Any]) -> list[Interval]:
    """Return the parts of ``minuend`` not covered by ``subtrahend``."""
    return _subtract(_normalize(minuend), _normalize(subtrahend))


def find_gaps(
    intervals: Iterable[Any],
    window: Interval | tuple[datetime, datetime] | None = None,
) -> list[Interval]:
    """Return the uncovered gaps in ``intervals``.

    Without ``window``, gaps lie between consecutive merged intervals.  With a
    ``window``, the gaps are the parts of the window not covered by any
    interval, so an empty input yields the whole window.
    """
    merged = _normalize(intervals)
    if window is None:
        return [Interval(a.end, b.start) for a, b in zip(merged, merged[1:])]
    return _subtract([_coerce(window)], merged)


def total_duration(intervals: Iterable[Any]) -> timedelta:
    """Return the total covered duration, counting overlaps only once."""
    return sum((iv.duration for iv in _normalize(intervals)), timedelta(0))
