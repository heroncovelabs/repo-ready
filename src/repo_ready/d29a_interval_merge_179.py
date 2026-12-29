"""Merge, intersect and subtract half-open UTC time intervals (variant d29a-179).

Pure standard library.  An :class:`Interval` covers ``[start, end)``: ``start``
is included and ``end`` is excluded, so back-to-back intervals touch without
overlapping.  Both bounds must be timezone-aware :class:`datetime.datetime`
values; they are normalised to UTC.  Naive datetimes, non-datetime values and
empty or reversed intervals (``end <= start``) are rejected.

Public functions accept any iterable of :class:`Interval` (``None`` is not
accepted as an empty collection) and return tuples sorted by start time:

- :func:`merge_intervals`: the union, with overlapping and adjacent intervals
  coalesced;
- :func:`intersect_intervals`: the overlap of two collections;
- :func:`subtract_intervals`: the parts of the first collection not covered by
  the second;
- :func:`find_gaps`: the uncovered stretches between intervals, optionally
  clipped to a window;
- :func:`total_duration`: the summed length of the union.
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

_ZERO = timedelta(0)


def _to_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if end <= start:
            raise ValueError("end must be strictly after start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start

    def overlaps(self, other: Interval) -> bool:
        """Return True if the two intervals share at least one instant."""
        _check_interval(other, "other")
        return self.start < other.end and other.start < self.end


def _check_interval(value: object, field: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{field} must be an Interval, got {type(value).__name__}")
    return value


def _collect(intervals: Iterable[Interval], field: str) -> tuple[Interval, ...]:
    if isinstance(intervals, (str, bytes, Interval)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{field} must be an iterable of Interval")
    items = tuple(intervals)
    for item in items:
        _check_interval(item, f"{field} item")
    return items


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-adjacent intervals."""
    items = sorted(_collect(intervals, "intervals"), key=lambda i: (i.start, i.end))
    merged: list[Interval] = []
    for item in items:
        if merged and item.start <= merged[-1].end:
            last = merged[-1]
            if item.end > last.end:
                merged[-1] = Interval(last.start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants covered by both collections, as merged intervals."""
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
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants in ``first`` that are not covered by ``second``."""
    a = merge_intervals(first)
    b = merge_intervals(second)
    result: list[Interval] = []
    j = 0
    for item in a:
        cursor = item.start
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


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> tuple[Interval, ...]:
    """Return the uncovered stretches between ``intervals``.

    Without ``window``, only gaps strictly between the first start and the last
    end are reported.  With ``window``, the window is the search range: gaps
    before the first interval and after the last one, up to the window bounds,
    are reported too.
    """
    if window is not None:
        _check_interval(window, "window")
        covered = intersect_intervals(intervals, (window,))
        return subtract_intervals((window,), covered)
    merged = merge_intervals(intervals)
    return tuple(
        Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])
    )


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the summed length of the union of ``intervals`` (overlaps counted once)."""
    total = _ZERO
    for item in merge_intervals(intervals):
        total += item.duration
    return total
