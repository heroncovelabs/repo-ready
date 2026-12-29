"""Merge, intersect and subtract half-open UTC timestamp intervals (d29a-159).

Pure standard library.  An :class:`Interval` covers the half-open range
``[start, end)`` of timezone-aware :class:`datetime.datetime` values.  Every
timestamp is normalised to UTC when the interval is built, so intervals
written with different offsets compare exactly.

Public functions:

- :func:`merge_intervals`: the canonical union, sorted, with overlapping and
  touching intervals joined.
- :func:`intersect_intervals`: the overlap of two collections.
- :func:`subtract_intervals`: the part of the first collection not covered
  by the second.
- :func:`find_gaps`: the uncovered parts of a window, with exact bounds.
- :func:`total_duration`: the exact covered time, as a :class:`timedelta`.

Results are always canonical: sorted by start, pairwise disjoint and never
touching, so two equal sets of time always give equal lists.  Invalid input
raises :class:`TypeError` (wrong kind of value) or :class:`ValueError`
(right kind, impossible value).  Inputs are never modified.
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


@dataclass(frozen=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``.

    Both bounds must be timezone-aware :class:`datetime` instances.  They are
    converted to UTC on construction, so ``start`` and ``end`` are always UTC.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise ValueError(
                f"interval start must be before end, got start={start.isoformat()} "
                f"end={end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval; always positive."""
        return self.end - self.start


def _to_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(
            f"interval {field} must be a datetime, got {type(value).__name__}"
        )
    if value.utcoffset() is None:
        raise ValueError(f"interval {field} must be timezone-aware, got a naive datetime")
    try:
        return value.astimezone(_UTC)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"interval {field} is out of the representable UTC range") from exc


def _checked_intervals(values: object, name: str) -> list[Interval]:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable of Interval, not {type(values).__name__}")
    if not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval, got {type(values).__name__}")
    result: list[Interval] = []
    for index, item in enumerate(values):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, got {type(item).__name__}"
            )
        result.append(item)
    return result


def _canonical(intervals: list[Interval]) -> list[Interval]:
    """Sort and join overlapping or touching intervals."""
    ordered = sorted(intervals, key=lambda iv: (iv.start, iv.end))
    merged: list[Interval] = []
    for iv in ordered:
        if merged and iv.start <= merged[-1].end:
            if iv.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, iv.end)
        else:
            merged.append(iv)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals.

    An empty input gives an empty list.  Duplicates and overlaps collapse, and
    ``[a, b)`` with ``[b, c)`` becomes ``[a, c)``.
    """
    return _canonical(_checked_intervals(intervals, "intervals"))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> list[Interval]:
    """Return the time covered by both collections, in canonical form.

    Touching intervals share no time, so they produce no overlap.
    """
    a = merge_intervals(first)
    b = merge_intervals(second)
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
    first: Iterable[Interval], second: Iterable[Interval]
) -> list[Interval]:
    """Return the time covered by ``first`` but not by ``second``, in canonical form."""
    a = merge_intervals(first)
    b = merge_intervals(second)
    result: list[Interval] = []
    j = 0
    for iv in a:
        cursor = iv.start
        # Skip cut intervals that end before this one starts.
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < iv.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            if cursor >= iv.end:
                break
            k += 1
        if cursor < iv.end:
            result.append(Interval(cursor, iv.end))
    return result


def find_gaps(intervals: Iterable[Interval], window: Interval) -> list[Interval]:
    """Return the parts of ``window`` that no interval in ``intervals`` covers.

    The gaps are exact sub-intervals of ``window`` in ascending order.  A
    window fully covered gives an empty list; no intervals gives ``[window]``.
    """
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval, got {type(window).__name__}")
    return subtract_intervals([window], intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the exact total time covered by ``intervals``.

    Overlaps count once.  An empty input gives ``timedelta(0)``.
    """
    return sum((iv.duration for iv in merge_intervals(intervals)), timedelta(0))
