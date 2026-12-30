"""Half-open UTC timestamp interval algebra (variant d30b-149).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[a, b)`` and ``[b, c)`` touch and their union is contiguous.
Both bounds must be timezone-aware :class:`datetime.datetime` values; they are
normalised to UTC on construction.  Zero-length and reversed intervals are
rejected.

The module offers :func:`merge_intervals` (canonical union), :func:`intersect_intervals`,
:func:`subtract_intervals`, :func:`find_gaps` (uncovered parts of a window) and
:func:`total_duration`.  Every result is a sorted tuple of disjoint, non-touching
intervals, so output is deterministic.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Sequence

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]

_UTC = timezone.utc


def _to_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    try:
        offset = value.utcoffset()
    except Exception as exc:  # pragma: no cover - defensive, tzinfo is user code
        raise ValueError(f"{name} has an unusable tzinfo") from exc
    if offset is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(_UTC)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range when converted to UTC") from exc


@dataclass(frozen=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if not start < end:
            raise ValueError("interval must satisfy start < end (zero-length or reversed)")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


def _check_intervals(intervals: object, name: str) -> tuple[Interval, ...]:
    if not isinstance(intervals, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of Interval, got {type(intervals).__name__}")
    for item in intervals:
        if not isinstance(item, Interval):
            raise TypeError(f"{name} must contain only Interval, got {type(item).__name__}")
    return tuple(intervals)


def _check_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, got {type(value).__name__}")
    return value


def _canonical(intervals: Iterable[Interval]) -> list[Interval]:
    """Merge overlapping and touching intervals; input must be validated Intervals."""
    ordered = sorted(intervals, key=lambda iv: (iv.start, iv.end))
    merged: list[Interval] = []
    for iv in ordered:
        if merged and iv.start <= merged[-1].end:
            if iv.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, iv.end)
        else:
            merged.append(iv)
    return merged


def merge_intervals(intervals: Sequence[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals.

    An empty input yields an empty tuple.
    """
    return tuple(_canonical(_check_intervals(intervals, "intervals")))


def intersect_intervals(
    first: Sequence[Interval], second: Sequence[Interval]
) -> tuple[Interval, ...]:
    """Return the set of instants covered by both inputs, in canonical form."""
    a = _canonical(_check_intervals(first, "first"))
    b = _canonical(_check_intervals(second, "second"))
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
    return tuple(_canonical(result))


def subtract_intervals(
    base: Sequence[Interval], remove: Sequence[Interval]
) -> tuple[Interval, ...]:
    """Return the instants covered by ``base`` but not by ``remove``, in canonical form."""
    minuend = _canonical(_check_intervals(base, "base"))
    subtrahend = _canonical(_check_intervals(remove, "remove"))
    result: list[Interval] = []
    j = 0
    for iv in minuend:
        cursor = iv.start
        # Skip removals that end before this interval's remaining part.
        while j < len(subtrahend) and subtrahend[j].end <= cursor:
            j += 1
        k = j
        while k < len(subtrahend) and subtrahend[k].start < iv.end:
            cut = subtrahend[k]
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            if cut.end > cursor:
                cursor = cut.end
            k += 1
        if cursor < iv.end:
            result.append(Interval(cursor, iv.end))
    return tuple(_canonical(result))


def find_gaps(intervals: Sequence[Interval], window: Interval) -> tuple[Interval, ...]:
    """Return the parts of ``window`` not covered by any of ``intervals``."""
    _check_interval(window, "window")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Sequence[Interval]) -> timedelta:
    """Return the total covered time; overlaps are counted once."""
    merged = _canonical(_check_intervals(intervals, "intervals"))
    total = timedelta(0)
    for iv in merged:
        total += iv.duration
    return total
