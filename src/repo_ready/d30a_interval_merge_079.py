"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers the half-open span
``[start, end)``: ``start`` is included and ``end`` is excluded, so two
intervals that share only a boundary (``[a, b)`` and ``[b, c)``) are adjacent,
not overlapping.  Both bounds must be timezone-aware :class:`datetime.datetime`
values; they are normalised to UTC.  Naive datetimes, strings and other types
are rejected with :class:`TypeError`, and empty or reversed intervals
(``start >= end``) with :class:`ValueError`.

Every public function returns a list of :class:`Interval` objects sorted by
``start`` and never overlapping or touching, so the output is deterministic.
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
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} is out of range once converted to UTC") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise ValueError(f"interval must have start < end, got {start} >= {end}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start


def _check_items(items: object, field: str) -> list[Interval]:
    if isinstance(items, (str, bytes, Interval)) or not isinstance(items, Iterable):
        raise TypeError(f"{field} must be an iterable of Interval objects")
    result: list[Interval] = []
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{field}[{index}] must be an Interval, got {type(item).__name__}"
            )
        result.append(item)
    return result


def _merge(items: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for item in sorted(items, key=lambda i: (i.start, i.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals.

    Overlapping and adjacent intervals are combined.  An empty input gives ``[]``.
    """
    return _merge(_check_items(intervals, "intervals"))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> list[Interval]:
    """Return the parts covered by both ``first`` and ``second``."""
    a = _merge(_check_items(first, "first"))
    b = _merge(_check_items(second, "second"))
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
    return _merge(result)


def subtract_intervals(
    base: Iterable[Interval], remove: Iterable[Interval]
) -> list[Interval]:
    """Return the parts covered by ``base`` but not by ``remove``."""
    minuend = _merge(_check_items(base, "base"))
    subtrahend = _merge(_check_items(remove, "remove"))
    result: list[Interval] = []
    j = 0
    for piece in minuend:
        start = piece.start
        # Skip cut intervals that end before this piece begins.
        while j < len(subtrahend) and subtrahend[j].end <= start:
            j += 1
        k = j
        while k < len(subtrahend) and subtrahend[k].start < piece.end:
            cut = subtrahend[k]
            if cut.start > start:
                result.append(Interval(start, cut.start))
            start = max(start, cut.end)
            k += 1
        if start < piece.end:
            result.append(Interval(start, piece.end))
    return result


def find_gaps(
    intervals: Iterable[Interval], window_start: datetime, window_end: datetime
) -> list[Interval]:
    """Return the parts of ``[window_start, window_end)`` not covered by ``intervals``."""
    start = _to_utc(window_start, "window_start")
    end = _to_utc(window_end, "window_end")
    if start >= end:
        raise ValueError("window_start must be before window_end")
    window = Interval(start, end)
    return subtract_intervals([window], intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total time covered by ``intervals``, counting overlaps once."""
    merged = _merge(_check_items(intervals, "intervals"))
    return sum((item.duration for item in merged), timedelta())
