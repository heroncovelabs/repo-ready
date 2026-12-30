"""Half-open UTC interval utilities: merge, intersect, subtract, gaps, totals.

An :class:`Interval` covers the half-open range ``[start, end)``.  Both bounds
must be timezone-aware datetimes; they are normalised to UTC on construction.
Naive datetimes, non-datetime values and empty or reversed intervals
(``start >= end``) are rejected with ``TypeError`` or ``ValueError``.

Because intervals are half-open, ``[a, b)`` and ``[b, c)`` touch without
overlapping; :func:`merge_intervals` joins touching intervals into one.

All public functions return tuples sorted by ``(start, end)``, so identical
input always yields identical output.  Only the standard library is used.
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


def _to_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the representable UTC range") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise ValueError("interval start must be strictly before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start


def _coerce(intervals: object, name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, bytearray, dict)) or not isinstance(
        intervals, Iterable
    ):
        raise TypeError(f"{name} must be an iterable of Interval objects")
    result: list[Interval] = []
    for index, item in enumerate(intervals):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, not {type(item).__name__}"
            )
        result.append(item)
    return result


def _check_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, not {type(value).__name__}")
    return value


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the minimal sorted set of disjoint intervals covering the input.

    Overlapping and touching intervals are combined.  An empty input gives an
    empty tuple.
    """
    items = sorted(_coerce(intervals, "intervals"), key=lambda i: (i.start, i.end))
    merged: list[Interval] = []
    for item in items:
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the parts of ``left`` that are also covered by ``right``."""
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
    return tuple(result)


def subtract_intervals(
    minuend: Iterable[Interval], subtrahend: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the parts of ``minuend`` not covered by ``subtrahend``."""
    base = merge_intervals(minuend)
    cuts = merge_intervals(subtrahend)
    result: list[Interval] = []
    j = 0
    for interval in base:
        cursor = interval.start
        # Skip cuts that end before this interval starts.
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < interval.end:
            cut = cuts[k]
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            k += 1
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return tuple(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> tuple[Interval, ...]:
    """Return the exact uncovered parts of ``window`` not covered by ``intervals``."""
    _check_interval(window, "window")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total covered time, counting overlapping time only once."""
    total = timedelta(0)
    for interval in merge_intervals(intervals):
        total += interval.duration
    return total
