"""Half-open UTC timestamp interval utilities (variant d29a-029).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[a, b)`` and ``[b, c)`` touch but do not overlap.  Both
bounds must be timezone-aware datetimes whose UTC offset is zero.  An interval
with ``start == end`` is valid but empty; empty intervals never contribute to
merged output, intersections, subtractions, gaps or durations.

Public functions:

* :func:`merge_intervals` - union as sorted, non-overlapping, non-touching runs.
* :func:`intersect_intervals` - pairwise intersection of two interval sets.
* :func:`subtract_intervals` - parts of the first set not covered by the second.
* :func:`find_gaps` - uncovered parts of a window, with exact boundaries.
* :func:`total_duration` - summed length of the merged union.

Results are always tuples sorted by ``(start, end)``.  Only the standard
library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from collections.abc import Iterable
from typing import Tuple

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]

_ZERO = timedelta(0)


def _check_utc_datetime(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{name} must be timezone-aware (UTC)")
    if offset != _ZERO:
        raise ValueError(f"{name} must be in UTC (offset +00:00), got {offset}")
    return value


@dataclass(frozen=True)
class Interval:
    """A half-open ``[start, end)`` interval of UTC timestamps."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        _check_utc_datetime(self.start, "start")
        _check_utc_datetime(self.end, "end")
        if self.end < self.start:
            raise ValueError(
                f"end must not be before start (start={self.start.isoformat()}, "
                f"end={self.end.isoformat()})"
            )

    @property
    def duration(self) -> timedelta:
        """Length of the interval; zero for an empty interval."""
        return self.end - self.start

    @property
    def is_empty(self) -> bool:
        return self.start == self.end


def _check_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must contain Interval objects, not {type(value).__name__}")
    return value


def _collect(intervals: Iterable[Interval], name: str) -> Tuple[Interval, ...]:
    if isinstance(intervals, (str, bytes, Interval)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval objects")
    out = [_check_interval(item, name) for item in intervals]
    return tuple(out)


def _normalize(intervals: Iterable[Interval], name: str) -> Tuple[Interval, ...]:
    """Drop empty intervals, sort and merge overlapping or touching ones."""
    items = sorted(
        (iv for iv in _collect(intervals, name) if not iv.is_empty),
        key=lambda iv: (iv.start, iv.end),
    )
    merged: list[Interval] = []
    for iv in items:
        if merged and iv.start <= merged[-1].end:
            if iv.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, iv.end)
        else:
            merged.append(iv)
    return tuple(merged)


def merge_intervals(intervals: Iterable[Interval]) -> Tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching runs.

    Overlapping and touching intervals (``a.end == b.start``) are joined.
    Empty intervals are dropped.  An empty input gives an empty tuple.
    """
    return _normalize(intervals, "intervals")


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> Tuple[Interval, ...]:
    """Return the parts covered by both ``first`` and ``second``."""
    a = _normalize(first, "first")
    b = _normalize(second, "second")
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
    first: Iterable[Interval], second: Iterable[Interval]
) -> Tuple[Interval, ...]:
    """Return the parts of ``first`` that are not covered by ``second``."""
    a = _normalize(first, "first")
    b = _normalize(second, "second")
    result: list[Interval] = []
    j = 0
    for iv in a:
        cursor = iv.start
        # Skip cut intervals that end before this piece begins.
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < iv.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            if b[k].end > cursor:
                cursor = b[k].end
            k += 1
        if cursor < iv.end:
            result.append(Interval(cursor, iv.end))
    return tuple(result)


def find_gaps(
    intervals: Iterable[Interval],
    window_start: datetime,
    window_end: datetime,
) -> Tuple[Interval, ...]:
    """Return the parts of ``[window_start, window_end)`` not covered by ``intervals``."""
    _check_utc_datetime(window_start, "window_start")
    _check_utc_datetime(window_end, "window_end")
    if window_end < window_start:
        raise ValueError("window_end must not be before window_start")
    window = (Interval(window_start, window_end),)
    return subtract_intervals(window, intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total length covered by ``intervals``, counting overlaps once."""
    total = _ZERO
    for iv in _normalize(intervals, "intervals"):
        total += iv.duration
    return total
