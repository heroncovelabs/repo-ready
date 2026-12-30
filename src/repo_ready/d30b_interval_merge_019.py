"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` is the half-open span
``[start, end)`` between two timezone-aware :class:`datetime.datetime`
values.  Both bounds are converted to UTC on construction, so intervals in
different offsets compare exactly.

- ``start`` must be strictly before ``end``; empty and reversed intervals
  are rejected with :class:`ValueError`.
- A value that is not a :class:`datetime.datetime`, or a collection that
  holds a value that is not an :class:`Interval`, raises :class:`TypeError`.
- A naive datetime (no UTC offset) raises :class:`ValueError`.

Functions return tuples of :class:`Interval` sorted by start, so output is
deterministic.  Intervals that touch (``[a, b)`` and ``[b, c)``) are merged
into ``[a, c)``, because no instant is left uncovered between them.

Public API: :func:`merge_intervals`, :func:`intersect_intervals`,
:func:`subtract_intervals`, :func:`find_gaps` and :func:`total_duration`.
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
        raise ValueError(f"{field} must be timezone-aware, got naive {value!r}")
    try:
        return value.astimezone(timezone.utc)
    except OverflowError:
        raise ValueError(f"{field} is out of range for UTC: {value!r}") from None


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if not start < end:
            raise ValueError(f"interval must have start < end, got {start!r} >= {end!r}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


def _check_interval(value: object, field: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{field} must be an Interval, got {type(value).__name__}")
    return value


def _check_intervals(values: object, field: str) -> list[Interval]:
    if not isinstance(values, Iterable) or isinstance(values, (str, bytes, Interval)):
        raise TypeError(f"{field} must be an iterable of Interval, got {type(values).__name__}")
    return [_check_interval(item, f"{field} item") for item in values]


def _merged(items: list[Interval]) -> list[Interval]:
    """Coalesce already type-checked intervals into disjoint sorted ones."""
    result: list[Interval] = []
    for item in sorted(items, key=lambda i: (i.start, i.end)):
        if result and item.start <= result[-1].end:
            if item.end > result[-1].end:
                result[-1] = Interval(result[-1].start, item.end)
        else:
            result.append(item)
    return result


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the disjoint, sorted union of ``intervals``.

    Overlapping and touching intervals are joined.  An empty input gives an
    empty tuple.
    """
    return tuple(_merged(_check_intervals(intervals, "intervals")))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants covered by both collections, as disjoint intervals."""
    a = _merged(_check_intervals(first, "first"))
    b = _merged(_check_intervals(second, "second"))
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
    base: Iterable[Interval], removed: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants in ``base`` that are not covered by ``removed``."""
    left = _merged(_check_intervals(base, "base"))
    cuts = _merged(_check_intervals(removed, "removed"))
    result: list[Interval] = []
    j = 0
    for item in left:
        cursor = item.start
        # Skip cuts that end before this interval starts; they cannot affect later ones.
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < item.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> tuple[Interval, ...]:
    """Return the parts of ``window`` that no interval in ``intervals`` covers."""
    _check_interval(window, "window")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total time covered by ``intervals``, counting overlaps once."""
    return sum((item.duration for item in merge_intervals(intervals)), timedelta())
