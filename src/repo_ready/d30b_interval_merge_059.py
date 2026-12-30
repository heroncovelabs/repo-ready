"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers the half-open range
``[start, end)``: ``start`` is included and ``end`` is excluded, so
``[a, b)`` and ``[b, c)`` touch but do not overlap.  Both bounds must be
timezone-aware :class:`datetime.datetime` values; they are normalised to UTC.
Empty or reversed intervals (``start >= end``) are rejected.

Public functions accept any iterable of :class:`Interval` objects and return
tuples sorted by start time, so the results are deterministic:

- :func:`merge_intervals`: the disjoint union, with touching intervals joined;
- :func:`intersect_intervals`: the overlap of two interval sets;
- :func:`subtract_intervals`: the part of the first set not covered by the second;
- :func:`find_gaps`: the uncovered parts of a window;
- :func:`total_duration`: the covered time, counting overlaps once.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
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


def _check_bound(name: str, value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, OSError) as exc:
        raise ValueError(f"{name} is out of range for UTC") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _check_bound("start", self.start)
        end = _check_bound("end", self.end)
        if not start < end:
            raise ValueError("interval must satisfy start < end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


def _as_intervals(values: object, name: str) -> list[Interval]:
    if values is None or isinstance(values, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"{name} must be an iterable of Interval objects")
    if not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval objects")
    result: list[Interval] = []
    for index, item in enumerate(values):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, got {type(item).__name__}"
            )
        result.append(item)
    return result


def _merged(intervals: list[Interval]) -> list[Interval]:
    """Return disjoint, sorted intervals; touching ones are joined."""
    merged: list[Interval] = []
    for item in sorted(intervals, key=lambda iv: (iv.start, iv.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the disjoint union of ``intervals``, sorted by start.

    Overlapping and touching intervals are joined.  An empty input gives ``()``.
    """
    return tuple(_merged(_as_intervals(intervals, "intervals")))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by both ``first`` and ``second``, sorted."""
    a = _merged(_as_intervals(first, "first"))
    b = _merged(_as_intervals(second, "second"))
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
    """Return the parts of ``first`` not covered by ``second``, sorted."""
    a = _merged(_as_intervals(first, "first"))
    b = _merged(_as_intervals(second, "second"))
    result: list[Interval] = []
    j = 0
    for item in a:
        cursor = item.start
        # Skip cutters that end before this piece; later pieces start later,
        # so they can never affect a subsequent piece either.
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < item.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            if b[k].end > cursor:
                cursor = b[k].end
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> tuple[Interval, ...]:
    """Return the parts of ``window`` that no interval in ``intervals`` covers."""
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval, got {type(window).__name__}")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the covered time of ``intervals``, counting overlaps once."""
    return sum((iv.duration for iv in _merged(_as_intervals(intervals, "intervals"))), timedelta())
