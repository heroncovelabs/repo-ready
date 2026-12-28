"""Merge, intersect and subtract half-open UTC time intervals (variant d28f-009).

An :class:`Interval` covers the half-open range ``[start, end)``: ``start`` is
included, ``end`` is excluded, and ``start`` must be strictly before ``end``.
Both bounds must be timezone-aware :class:`datetime.datetime` values whose UTC
offset is exactly zero; naive datetimes and other offsets are rejected rather
than guessed at.

Public functions take any iterable of :class:`Interval` objects, validate every
element before using it, and return tuples sorted by ``(start, end)``.  Results
are fully normalized: overlapping *and* adjacent intervals are merged, so
``[a, b)`` and ``[b, c)`` become ``[a, c)``.

* :func:`merge_intervals` - union of the inputs as disjoint intervals.
* :func:`intersect_intervals` - pairwise overlap of two interval collections.
* :func:`subtract_intervals` - parts of ``minuend`` not covered by ``subtrahend``.
* :func:`find_gaps` - parts of a window not covered by the inputs.
* :func:`total_duration` - summed length of the union, as a :class:`datetime.timedelta`.

Only the Python standard library is used.  Errors: :class:`TypeError` for a
value of the wrong type, :class:`ValueError` for a right-typed value that is
invalid (naive or non-UTC datetime, empty or inverted interval).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]

_ZERO = timedelta(0)


def _validate_bound(name: str, value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if value.tzinfo is None or offset is None:
        raise ValueError(f"{name} must be timezone-aware UTC, got a naive datetime")
    if offset != _ZERO:
        raise ValueError(f"{name} must be in UTC (offset +00:00), got offset {offset}")
    return value


@dataclass(frozen=True, slots=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _validate_bound("start", self.start)
        end = _validate_bound("end", self.end)
        if not start < end:
            raise ValueError(f"interval must satisfy start < end, got {start.isoformat()} .. {end.isoformat()}")

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


def _coerce_intervals(name: str, intervals: object) -> list[Interval]:
    if isinstance(intervals, (str, bytes, bytearray)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval, got {type(intervals).__name__}")
    result: list[Interval] = []
    for index, item in enumerate(intervals):
        if not isinstance(item, Interval):
            raise TypeError(f"{name}[{index}] must be an Interval, got {type(item).__name__}")
        result.append(item)
    return result


def _normalize(intervals: list[Interval]) -> list[Interval]:
    """Sort and merge overlapping or adjacent intervals. Input must be validated."""
    merged: list[Interval] = []
    for item in sorted(intervals, key=lambda i: (i.start, i.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-adjacent intervals.

    An empty input yields an empty tuple.
    """
    return tuple(_normalize(_coerce_intervals("intervals", intervals)))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the times covered by both ``first`` and ``second``."""
    a = _normalize(_coerce_intervals("first", first))
    b = _normalize(_coerce_intervals("second", second))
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
    minuend: Iterable[Interval], subtrahend: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the times covered by ``minuend`` but not by ``subtrahend``."""
    a = _normalize(_coerce_intervals("minuend", minuend))
    b = _normalize(_coerce_intervals("subtrahend", subtrahend))
    result: list[Interval] = []
    j = 0
    for item in a:
        cursor = item.start
        # Skip subtrahend intervals that end before this one starts.
        while j < len(b) and b[j].end <= item.start:
            j += 1
        k = j
        while k < len(b) and b[k].start < item.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> tuple[Interval, ...]:
    """Return the parts of ``window`` not covered by ``intervals``.

    Equivalent to subtracting the coverage of ``intervals`` from ``window``.
    """
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval, got {type(window).__name__}")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total time covered by ``intervals``, counting overlaps once."""
    merged = _normalize(_coerce_intervals("intervals", intervals))
    total = _ZERO
    for item in merged:
        total += item.duration
    return total
