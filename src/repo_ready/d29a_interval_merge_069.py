"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d29a-069).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[a, b)`` and ``[b, c)`` touch but do not overlap.  Both
bounds must be timezone-aware :class:`datetime.datetime` values; they are
normalised to UTC.  Naive datetimes, non-datetime values and empty or
reversed intervals (``start >= end``) are rejected with an error.

All public functions accept any iterable of :class:`Interval` and return
tuples sorted by start time, so results are deterministic regardless of input
order.  Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List, Tuple

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "make_interval",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]

_UTC = timezone.utc


def _normalize_bound(name: str, value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    try:
        offset = value.utcoffset()
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} has an invalid UTC offset: {exc}") from None
    if offset is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(_UTC)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} cannot be converted to UTC: {exc}") from None


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``.

    Construct through :func:`make_interval` or directly; ``__post_init__``
    validates and normalises both bounds, so an invalid instance cannot be
    created.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _normalize_bound("start", self.start)
        end = _normalize_bound("end", self.end)
        if not start < end:
            raise ValueError(f"interval must satisfy start < end, got {start.isoformat()} .. {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    def contains(self, moment: datetime) -> bool:
        """Return True if ``moment`` lies in ``[start, end)``."""
        point = _normalize_bound("moment", moment)
        return self.start <= point < self.end


def make_interval(start: datetime, end: datetime) -> Interval:
    """Validate ``start`` and ``end`` and return an :class:`Interval`."""
    return Interval(start, end)


def _coerce_intervals(name: str, intervals: Iterable[Interval]) -> List[Interval]:
    if isinstance(intervals, (str, bytes)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval, got {type(intervals).__name__}")
    result: List[Interval] = []
    for index, item in enumerate(intervals):
        if not isinstance(item, Interval):
            raise TypeError(f"{name}[{index}] must be an Interval, got {type(item).__name__}")
        result.append(item)
    return result


def merge_intervals(intervals: Iterable[Interval]) -> Tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals."""
    items = sorted(_coerce_intervals("intervals", intervals))
    merged: List[Interval] = []
    for item in items:
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> Tuple[Interval, ...]:
    """Return the sorted intersection of the unions of ``left`` and ``right``."""
    a = merge_intervals(left)
    b = merge_intervals(right)
    result: List[Interval] = []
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
) -> Tuple[Interval, ...]:
    """Return the parts of the union of ``minuend`` not covered by ``subtrahend``."""
    a = merge_intervals(minuend)
    b = merge_intervals(subtrahend)
    result: List[Interval] = []
    j = 0
    for item in a:
        cursor = item.start
        # Skip cut intervals that end before this one starts.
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


def find_gaps(intervals: Iterable[Interval], window: Interval) -> Tuple[Interval, ...]:
    """Return the parts of ``window`` not covered by any of ``intervals``."""
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval, got {type(window).__name__}")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total length of the union of ``intervals`` (overlaps counted once)."""
    total = timedelta(0)
    for item in merge_intervals(intervals):
        total += item.duration
    return total
