"""Half-open UTC timestamp interval utilities (variant d29a-169).

An :class:`Interval` covers the half-open range ``[start, end)``: ``start`` is
included and ``end`` is excluded, so ``[a, b)`` and ``[b, c)`` touch but do not
overlap.  Both bounds must be timezone-aware :class:`datetime.datetime` values;
they are normalised to UTC.  Naive datetimes, non-datetime values and empty or
reversed intervals (``end <= start``) are rejected.

Public functions:

* :func:`merge_intervals` - union of intervals as sorted, disjoint, non-touching
  intervals.
* :func:`intersect_intervals` - pairwise overlap of two interval collections.
* :func:`subtract_intervals` - parts of one collection not covered by another.
* :func:`find_gaps` - uncovered parts of a window, given covering intervals.
* :func:`total_duration` - total covered time of a collection (overlaps counted once).

Results are always tuples sorted by ``(start, end)``.  Only the standard library
is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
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


def _to_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    try:
        offset = value.utcoffset()
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} has an invalid UTC offset: {exc}") from exc
    if offset is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(_UTC)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is out of range when converted to UTC") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if end <= start:
            raise ValueError(f"interval must be non-empty: start={start.isoformat()} end={end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


def _iter_intervals(intervals: object, name: str) -> Iterator[Interval]:
    if isinstance(intervals, (str, bytes, bytearray, Interval, datetime)) or not isinstance(
        intervals, Iterable
    ):
        raise TypeError(f"{name} must be an iterable of Interval, got {type(intervals).__name__}")
    for index, item in enumerate(intervals):
        if not isinstance(item, Interval):
            raise TypeError(f"{name}[{index}] must be an Interval, got {type(item).__name__}")
        yield item


def _check_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, got {type(value).__name__}")
    return value


def _merged(intervals: Iterable[Interval]) -> list[Interval]:
    """Return sorted, disjoint, non-touching intervals covering the same time."""
    ordered = sorted(intervals, key=lambda iv: (iv.start, iv.end))
    result: list[Interval] = []
    for iv in ordered:
        if result and iv.start <= result[-1].end:
            if iv.end > result[-1].end:
                result[-1] = Interval(result[-1].start, iv.end)
        else:
            result.append(iv)
    return result


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Union of ``intervals``; overlapping and touching intervals are joined.

    An empty input yields an empty tuple.
    """
    return tuple(_merged(_iter_intervals(intervals, "intervals")))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Time covered by both collections, as sorted disjoint intervals."""
    a = _merged(_iter_intervals(first, "first"))
    b = _merged(_iter_intervals(second, "second"))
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
    base: Iterable[Interval], remove: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Time covered by ``base`` but not by ``remove``, as sorted disjoint intervals."""
    minuend = _merged(_iter_intervals(base, "base"))
    subtrahend = _merged(_iter_intervals(remove, "remove"))
    result: list[Interval] = []
    j = 0
    for iv in minuend:
        # Skip removal intervals that end before this interval starts.
        while j < len(subtrahend) and subtrahend[j].end <= iv.start:
            j += 1
        cursor = iv.start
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
    return tuple(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> tuple[Interval, ...]:
    """Parts of ``window`` not covered by any of ``intervals``.

    Returns an empty tuple when ``window`` is fully covered.
    """
    _check_interval(window, "window")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Total covered time of ``intervals``; overlapping time is counted once."""
    merged = _merged(_iter_intervals(intervals, "intervals"))
    total = timedelta(0)
    for iv in merged:
        total += iv.duration
    return total
