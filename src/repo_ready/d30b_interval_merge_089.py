"""Merge, intersect and subtract half-open UTC timestamp intervals.

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[1, 2)`` and ``[2, 3)`` touch and are merged into ``[1, 3)``.
Both bounds must be timezone-aware ``datetime`` values; they are normalized to
UTC on construction.  Zero-length and reversed intervals are rejected.

All functions return sorted, non-overlapping, non-touching tuples of
:class:`Interval`, so identical input always yields identical output.  Only the
standard library is used.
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


@dataclass(frozen=True, order=True)
class Interval:
    """Half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = getattr(self, name)
            if not isinstance(value, datetime):
                raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
            offset = value.utcoffset()
            if offset is None:
                raise ValueError(f"{name} must be timezone-aware")
            object.__setattr__(self, name, value.astimezone(timezone.utc))
        if self.start >= self.end:
            raise ValueError("interval start must be strictly before its end")

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start


def _checked_intervals(intervals: Iterable[Interval], name: str) -> list[Interval]:
    """Return ``intervals`` as a list, rejecting non-iterables and non-Interval items."""
    if isinstance(intervals, (str, bytes, Interval)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval objects")
    items: list[Interval] = []
    for item in intervals:
        if not isinstance(item, Interval):
            raise TypeError(f"{name} items must be Interval objects, not {type(item).__name__}")
        items.append(item)
    return items


def _coalesce(items: list[Interval]) -> list[Interval]:
    """Sort already-validated intervals and merge overlapping or touching ones."""
    merged: list[Interval] = []
    for item in sorted(items, key=lambda iv: (iv.start, iv.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals.

    An empty input yields an empty list.  Overlapping and touching intervals
    are combined.
    """
    return _coalesce(_checked_intervals(intervals, "intervals"))


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> list[Interval]:
    """Return the parts covered by both ``left`` and ``right``."""
    a = merge_intervals(left)
    b = merge_intervals(right)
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
    base: Iterable[Interval], removed: Iterable[Interval]
) -> list[Interval]:
    """Return the parts covered by ``base`` but not by ``removed``."""
    result = merge_intervals(base)
    for cut in merge_intervals(removed):
        pieces: list[Interval] = []
        for piece in result:
            if cut.end <= piece.start or piece.end <= cut.start:
                pieces.append(piece)
                continue
            if piece.start < cut.start:
                pieces.append(Interval(piece.start, cut.start))
            if cut.end < piece.end:
                pieces.append(Interval(cut.end, piece.end))
        result = pieces
    return result


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> list[Interval]:
    """Return the uncovered stretches of ``intervals``.

    Without ``window`` the gaps are the holes between the first and last
    covered instants.  With ``window`` (``None`` means "not given"), the gaps
    are the parts of ``window`` that no interval covers.
    """
    if window is not None and not isinstance(window, Interval):
        raise TypeError("window must be an Interval or None")
    covered = merge_intervals(intervals)
    if window is None:
        return [
            Interval(prev.end, nxt.start)
            for prev, nxt in zip(covered, covered[1:])
        ]
    return subtract_intervals([window], covered)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total time covered by ``intervals``, counting overlaps once."""
    return sum((iv.duration for iv in merge_intervals(intervals)), timedelta())
