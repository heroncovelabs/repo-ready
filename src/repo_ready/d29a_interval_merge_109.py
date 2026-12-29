"""Half-open UTC interval utilities (variant d29a-109).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[a, b)`` and ``[b, c)`` touch but do not overlap.  Both
endpoints must be timezone-aware ``datetime`` values; they are normalised to
UTC on construction.  Naive datetimes are rejected because their meaning
depends on the machine's local time zone.

The public functions return tuples of non-empty, sorted, non-overlapping and
non-touching intervals, so identical inputs always produce identical outputs.
Only the standard library is used.

Errors: a value of the wrong type raises ``TypeError``; a value of the right
type that breaks a rule (naive datetime, empty or reversed interval) raises
``ValueError``.  ``None`` is never treated as "not given".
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


@dataclass(frozen=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _utc(self.start, "start")
        end = _utc(self.end, "end")
        if start >= end:
            raise ValueError("interval start must be strictly before its end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


def _utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
    if value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range for UTC") from exc


def _checked_intervals(intervals: Iterable[Interval], name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval objects")
    checked: list[Interval] = []
    for item in intervals:
        if not isinstance(item, Interval):
            raise TypeError(f"{name} must contain only Interval objects, not {type(item).__name__}")
        checked.append(item)
    return checked


def _normalize(intervals: list[Interval]) -> list[Interval]:
    """Sort and coalesce overlapping or touching intervals."""
    merged: list[Interval] = []
    for item in sorted(intervals, key=lambda iv: (iv.start, iv.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals.

    An empty input gives an empty tuple.
    """
    return tuple(_normalize(_checked_intervals(intervals, "intervals")))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the overlap of two interval collections (their union each first)."""
    a = _normalize(_checked_intervals(first, "first"))
    b = _normalize(_checked_intervals(second, "second"))
    result: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i].start, b[j].start)
        hi = min(a[i].end, b[j].end)
        if lo < hi:
            result.append(Interval(lo, hi))
        if a[i].end <= b[j].end:
            i += 1
        else:
            j += 1
    return tuple(result)


def subtract_intervals(
    base: Iterable[Interval], removed: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the parts of ``base`` not covered by ``removed``."""
    base_norm = _normalize(_checked_intervals(base, "base"))
    removed_norm = _normalize(_checked_intervals(removed, "removed"))
    result: list[Interval] = []
    for part in base_norm:
        cursor = part.start
        for cut in removed_norm:
            if cut.end <= cursor:
                continue
            if cut.start >= part.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= part.end:
                break
        if cursor < part.end:
            result.append(Interval(cursor, part.end))
    return tuple(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> tuple[Interval, ...]:
    """Return the exact uncovered sub-intervals of ``window``.

    ``window`` must be an :class:`Interval`; an empty ``intervals`` input
    yields ``(window,)``.
    """
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval, not {type(window).__name__}")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total covered time; overlaps are counted once."""
    merged = _normalize(_checked_intervals(intervals, "intervals"))
    total = timedelta(0)
    for item in merged:
        total += item.duration
    return total
