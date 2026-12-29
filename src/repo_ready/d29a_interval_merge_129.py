"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d29a-129).

An :class:`Interval` covers the half-open range ``[start, end)``: ``start`` is
included, ``end`` is excluded, so ``[a, b)`` and ``[b, c)`` touch but do not
overlap.  Both bounds must be timezone-aware :class:`datetime.datetime`
values; they are normalised to UTC on construction.  Naive datetimes and
non-datetime values are rejected, and an interval must have ``start < end``.

Every function returns lists sorted by ``start`` in which intervals are
disjoint and non-touching (the canonical form), so output is deterministic
for any input order.  Only the standard library is used.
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

_UTC = timezone.utc


def _to_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware (naive datetimes are rejected)")
    try:
        return value.astimezone(_UTC)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} cannot be represented in UTC: {exc}") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """Half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if not start < end:
            raise ValueError(f"interval must satisfy start < end, got {start.isoformat()} .. {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


def _coerce_intervals(values: Iterable[Interval], name: str) -> list[Interval]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval, got {type(values).__name__}")
    result: list[Interval] = []
    for index, item in enumerate(values):
        if not isinstance(item, Interval):
            raise TypeError(f"{name}[{index}] must be an Interval, got {type(item).__name__}")
        result.append(item)
    return result


def _canonical(intervals: Iterable[Interval], name: str) -> list[Interval]:
    """Sort and merge overlapping or touching intervals."""
    items = sorted(_coerce_intervals(intervals, name), key=lambda iv: (iv.start, iv.end))
    merged: list[Interval] = []
    for iv in items:
        if merged and iv.start <= merged[-1].end:
            if iv.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, iv.end)
        else:
            merged.append(iv)
    return merged


def _require_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, got {type(value).__name__}")
    return value


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals.

    An empty input yields an empty list.
    """
    return _canonical(intervals, "intervals")


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> list[Interval]:
    """Return the set of times covered by both ``first`` and ``second``."""
    a = _canonical(first, "first")
    b = _canonical(second, "second")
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
    """Return the times in ``minuend`` that are not covered by ``subtrahend``."""
    a = _canonical(minuend, "minuend")
    b = _canonical(subtrahend, "subtrahend")
    result: list[Interval] = []
    j = 0
    for iv in a:
        # Skip subtrahend intervals that end before this interval starts.
        while j < len(b) and b[j].end <= iv.start:
            j += 1
        cursor = iv.start
        k = j
        while k < len(b) and b[k].start < iv.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            k += 1
        if cursor < iv.end:
            result.append(Interval(cursor, iv.end))
    return result


def find_gaps(intervals: Iterable[Interval], window: Interval) -> list[Interval]:
    """Return the parts of ``window`` not covered by any of ``intervals``."""
    _require_interval(window, "window")
    return subtract_intervals([window], intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total covered time, counting overlapping time only once.

    An empty input yields ``timedelta(0)``.
    """
    total = timedelta(0)
    for iv in _canonical(intervals, "intervals"):
        total += iv.duration
    return total
