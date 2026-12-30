"""Merge, intersect and subtract half-open UTC timestamp intervals.

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so two intervals that touch (``a.end == b.start``) are adjacent
and merge into one.  Both bounds must be timezone-aware ``datetime`` values
with ``start < end``; they are normalised to UTC on construction.

All public functions return lists of disjoint, sorted, non-adjacent intervals
(the canonical form produced by :func:`merge_intervals`), so output is fully
deterministic for any input order.  Invalid arguments raise ``TypeError`` (wrong
type) or ``ValueError`` (right type, unusable value).  Only the standard library
is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = getattr(self, name)
            if not isinstance(value, datetime):
                raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"{name} must be timezone-aware")
            try:
                normalised = value.astimezone(UTC)
            except (OverflowError, ValueError) as exc:
                raise ValueError(f"{name} cannot be expressed in UTC") from exc
            object.__setattr__(self, name, normalised)
        if not self.start < self.end:
            raise ValueError("start must be strictly before end")

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


def _check_intervals(intervals: object, arg: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, bytearray)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{arg} must be an iterable of Interval objects")
    result: list[Interval] = []
    for item in intervals:
        if not isinstance(item, Interval):
            raise TypeError(f"{arg} must contain only Interval objects, not {type(item).__name__}")
        result.append(item)
    return result


def _check_interval(value: object, arg: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{arg} must be an Interval, not {type(value).__name__}")
    return value


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-adjacent intervals.

    Overlapping and touching intervals are combined.  An empty input gives ``[]``.
    """
    items = sorted(_check_intervals(intervals, "intervals"), key=lambda iv: (iv.start, iv.end))
    merged: list[Interval] = []
    for item in items:
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> list[Interval]:
    """Return the set of instants covered by both ``left`` and ``right``."""
    a = merge_intervals(left)
    b = merge_intervals(right)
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
    return merge_intervals(result)


def subtract_intervals(
    base: Iterable[Interval], remove: Iterable[Interval]
) -> list[Interval]:
    """Return the instants covered by ``base`` but not by ``remove``."""
    minuend = merge_intervals(base)
    subtrahend = merge_intervals(remove)
    result: list[Interval] = []
    j = 0
    for piece in minuend:
        cursor = piece.start
        # Skip removal intervals that end before this piece starts.
        while j < len(subtrahend) and subtrahend[j].end <= cursor:
            j += 1
        k = j
        while k < len(subtrahend) and subtrahend[k].start < piece.end:
            cut = subtrahend[k]
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            k += 1
        if cursor < piece.end:
            result.append(Interval(cursor, piece.end))
    return merge_intervals(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> list[Interval]:
    """Return the parts of ``window`` that no interval in ``intervals`` covers."""
    _check_interval(window, "window")
    return subtract_intervals([window], intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total covered time, counting overlapping time only once.

    An empty input gives ``timedelta(0)``.
    """
    merged = merge_intervals(intervals)
    return sum((iv.duration for iv in merged), timedelta(0))
