"""Merge, intersect and subtract half-open UTC time intervals (variant d28f-119).

Pure standard library.  An :class:`Interval` covers the half-open range
``[start, end)``: ``start`` is included, ``end`` is excluded.  Both bounds
must be timezone-aware :class:`datetime.datetime` values; they are normalised
to UTC on construction, so intervals in different offsets compare correctly.
Naive datetimes, non-datetime values and empty or reversed ranges
(``start >= end``) are rejected with :class:`TypeError` or :class:`ValueError`.

Public functions:

- :func:`merge_intervals`: the sorted, disjoint union; overlapping and
  touching intervals (``a.end == b.start``) are joined.
- :func:`intersect_intervals`: the time covered by both inputs.
- :func:`subtract_intervals`: the time covered by the first input but not the
  second.
- :func:`find_gaps`: the uncovered time between merged intervals, or inside an
  explicit window.
- :func:`total_duration`: the summed length of the merged union.

Every function returns a new list in ascending order of ``start``; results
never contain empty intervals.  Inputs may be any iterable of
:class:`Interval`; they are consumed once and never mutated.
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


def _to_utc(name: str, value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is out of range when converted to UTC") from exc


@dataclass(frozen=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc("start", self.start)
        end = _to_utc("end", self.end)
        if start >= end:
            raise ValueError("start must be strictly before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start


def _checked_list(name: str, intervals: Iterable[Interval]) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Interval)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval")
    result: list[Interval] = []
    for item in intervals:
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name} must contain only Interval, not {type(item).__name__}"
            )
        result.append(item)
    return result


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the sorted, disjoint union of ``intervals``.

    Overlapping and touching intervals are joined into one.  An empty input
    gives an empty list.
    """
    items = sorted(_checked_list("intervals", intervals), key=lambda i: (i.start, i.end))
    merged: list[Interval] = []
    for item in items:
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> list[Interval]:
    """Return the time covered by both ``first`` and ``second``."""
    a = merge_intervals(_checked_list("first", first))
    b = merge_intervals(_checked_list("second", second))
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
    return result


def subtract_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> list[Interval]:
    """Return the time covered by ``first`` but not by ``second``."""
    a = merge_intervals(_checked_list("first", first))
    b = merge_intervals(_checked_list("second", second))
    result: list[Interval] = []
    j = 0
    for item in a:
        cursor = item.start
        # Skip cut-intervals that end before this one starts.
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
    return result


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> list[Interval]:
    """Return the uncovered time between ``intervals``.

    With ``window=None`` the gaps lie between the merged intervals only.  With
    a ``window`` the result is the part of the window not covered by any
    interval, including any uncovered time before the first or after the last
    interval.  ``window=None`` means "not given"; any other non-Interval value
    raises :class:`TypeError`.
    """
    merged = merge_intervals(_checked_list("intervals", intervals))
    if window is None:
        return [
            Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])
        ]
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval, not {type(window).__name__}")
    return subtract_intervals([window], merged)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total length of the union of ``intervals``.

    Overlapping time is counted once.  An empty input gives ``timedelta(0)``.
    """
    return sum((i.duration for i in merge_intervals(intervals)), timedelta(0))
