"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d29a-149).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[0, 5)`` and ``[5, 9)`` touch without overlapping and their
union is ``[0, 9)`` with no gap.  Both bounds must be timezone-aware
:class:`datetime.datetime` values; they are converted to UTC on construction.
An interval with ``start == end`` is valid but empty and covers nothing.

All public functions validate every argument and every element before use and
raise :class:`TypeError` for values of the wrong type and :class:`ValueError`
for wrong values (naive datetimes, ``end < start``).  Results are tuples of
:class:`Interval` sorted by ``(start, end)``, so identical input always yields
identical output.  Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "gaps_within",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]


def _check_datetime(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range when converted to UTC") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _check_datetime(self.start, "start")
        end = _check_datetime(self.end, "end")
        if end < start:
            raise ValueError("end must not be before start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval; zero for an empty interval."""
        return self.end - self.start

    @property
    def is_empty(self) -> bool:
        """True when ``start == end``."""
        return self.start == self.end


def _coerce_intervals(intervals: object, name: str) -> tuple[Interval, ...]:
    """Return every element as an Interval, rejecting anything else."""
    if intervals is None:
        raise TypeError(f"{name} must be an iterable of Interval, not None")
    if isinstance(intervals, (str, bytes, Interval)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval")
    items = tuple(intervals)
    for item in items:
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name} must contain only Interval, not {type(item).__name__}"
            )
    return items


def _normalize(intervals: object, name: str) -> tuple[Interval, ...]:
    """Drop empty intervals, sort and merge overlapping or touching ones."""
    items = sorted(
        (iv for iv in _coerce_intervals(intervals, name) if not iv.is_empty),
        key=lambda iv: (iv.start, iv.end),
    )
    merged: list[Interval] = []
    for iv in items:
        if merged and iv.start <= merged[-1].end:
            if iv.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, iv.end)
        else:
            merged.append(iv)
    return tuple(merged)


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, non-touching intervals.

    Overlapping and touching intervals are combined; empty intervals are dropped.
    """
    return _normalize(intervals, "intervals")


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the times covered by both inputs, as merged intervals."""
    a = _normalize(first, "first")
    b = _normalize(second, "second")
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
    minuend: Iterable[Interval], subtrahend: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the times covered by ``minuend`` but not by ``subtrahend``."""
    a = _normalize(minuend, "minuend")
    b = _normalize(subtrahend, "subtrahend")
    result: list[Interval] = []
    j = 0
    for iv in a:
        cursor = iv.start
        # Skip cut intervals that end before this interval starts.
        while j < len(b) and b[j].end <= iv.start:
            j += 1
        k = j
        while k < len(b) and b[k].start < iv.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            k += 1
        if cursor < iv.end:
            result.append(Interval(cursor, iv.end))
    return tuple(result)


def gaps_within(window: Interval, intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the parts of ``window`` not covered by ``intervals``.

    This is the exact uncovered set, reported as merged, sorted intervals.
    """
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval, not {type(window).__name__}")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total length covered by ``intervals``, counting overlaps once."""
    return sum((iv.duration for iv in _normalize(intervals, "intervals")), timedelta())
