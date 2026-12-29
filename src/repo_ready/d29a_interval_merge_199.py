"""Merge, intersect and subtract half-open UTC time intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: the start
instant is included and the end instant is excluded, so ``[a, b)`` and
``[b, c)`` touch but do not overlap.  Both bounds must be timezone-aware
``datetime`` objects; they are normalised to UTC.  An interval with
``start == end`` is empty and is ignored by every operation.

All functions return lists sorted by start instant with overlapping and
touching intervals coalesced, so the output is deterministic regardless of
input order.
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


def _utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _coerce(intervals: object, name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval")
    items = list(intervals)
    for item in items:
        if not isinstance(item, Interval):
            raise TypeError(f"{name} must contain only Interval, got {type(item).__name__}")
    return items


def _merge(items: Iterable[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    ordered = sorted((i for i in items if not i.is_empty), key=lambda i: (i.start, i.end))
    for iv in ordered:
        if merged and iv.start <= merged[-1].end:
            if iv.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, iv.end)
        else:
            merged.append(iv)
    return merged


@dataclass(frozen=True)
class Interval:
    """A half-open ``[start, end)`` interval of UTC instants."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _utc(self.start, "start")
        end = _utc(self.end, "end")
        if start > end:
            raise ValueError(f"interval start {start.isoformat()} is after end {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    @property
    def is_empty(self) -> bool:
        return self.start == self.end


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the disjoint, sorted union of ``intervals``.

    Overlapping and touching intervals are coalesced; empty intervals are dropped.
    """
    return _merge(_coerce(intervals, "intervals"))


def intersect_intervals(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Return the instants covered by both ``left`` and ``right``."""
    a = _merge(_coerce(left, "left"))
    b = _merge(_coerce(right, "right"))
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


def subtract_intervals(base: Iterable[Interval], removals: Iterable[Interval]) -> list[Interval]:
    """Return the instants covered by ``base`` but not by ``removals``."""
    base_merged = _merge(_coerce(base, "base"))
    cut = _merge(_coerce(removals, "removals"))
    result: list[Interval] = []
    j = 0
    for iv in base_merged:
        cursor = iv.start
        while j < len(cut) and cut[j].end <= cursor:
            j += 1
        k = j
        while k < len(cut) and cut[k].start < iv.end:
            if cut[k].start > cursor:
                result.append(Interval(cursor, cut[k].start))
            cursor = max(cursor, cut[k].end)
            k += 1
        if cursor < iv.end:
            result.append(Interval(cursor, iv.end))
    return result


def find_gaps(intervals: Iterable[Interval], window: Interval | None = None) -> list[Interval]:
    """Report the uncovered periods of ``intervals``.

    Without ``window`` the gaps are the spaces between consecutive merged
    intervals.  With ``window`` the gaps are the parts of the window that no
    interval covers, including leading and trailing gaps.
    """
    merged = _merge(_coerce(intervals, "intervals"))
    if window is None:
        return [Interval(a.end, b.start) for a, b in zip(merged, merged[1:])]
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval, got {type(window).__name__}")
    return subtract_intervals([window], merged)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total time covered by ``intervals``, counting overlaps once."""
    return sum((iv.duration for iv in _merge(_coerce(intervals, "intervals"))), timedelta(0))
