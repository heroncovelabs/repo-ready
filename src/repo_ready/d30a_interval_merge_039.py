"""Merge, intersect and subtract half-open UTC timestamp intervals (d30a-039).

Pure standard library.  An :class:`Interval` is the half-open range
``[start, end)`` of timezone-aware datetimes.  Every value is normalised to
UTC on construction, so equal instants compare equal regardless of the offset
they were written with.

Public functions:

- :func:`merge_intervals`: union of intervals as sorted, disjoint, non-touching
  intervals (touching intervals such as ``[a, b)`` and ``[b, c)`` are joined).
- :func:`intersect_intervals`: intersection of two interval collections.
- :func:`subtract_intervals`: parts of the first collection not covered by the
  second.
- :func:`find_gaps`: uncovered parts of a window not covered by the intervals.
- :func:`total_duration`: total covered time of the union of the intervals.

Inputs are validated strictly.  A wrong type raises :class:`TypeError`; a
value of the right type that is unusable (naive datetime, empty or reversed
interval, out-of-range value, malformed pair) raises :class:`ValueError`.
Results are always returned as tuples sorted by ``(start, end)``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Union

__all__ = [
    "Interval",
    "IntervalLike",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]


def _to_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, not {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} is out of range for UTC: {exc}") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """Half-open UTC interval ``[start, end)``; ``start`` must be before ``end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if not start < end:
            raise ValueError(
                f"interval must satisfy start < end, got {start.isoformat()} "
                f"to {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    def contains(self, instant: datetime) -> bool:
        """Return True when ``instant`` lies in ``[start, end)``."""
        value = _to_utc(instant, "instant")
        return self.start <= value < self.end


IntervalLike = Union[Interval, Sequence[datetime]]


def _coerce(item: object, index: int) -> Interval:
    if isinstance(item, Interval):
        return item
    if isinstance(item, (str, bytes, bytearray)) or not isinstance(item, Sequence):
        raise TypeError(
            f"interval #{index} must be an Interval or a (start, end) pair, "
            f"not {type(item).__name__}"
        )
    if len(item) != 2:
        raise ValueError(
            f"interval #{index} must have exactly 2 items, got {len(item)}"
        )
    try:
        return Interval(item[0], item[1])
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"interval #{index}: {exc}") from exc


def _coerce_all(intervals: object, name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, bytearray)) or not isinstance(
        intervals, Iterable
    ):
        raise TypeError(f"{name} must be an iterable of intervals")
    return [_coerce(item, index) for index, item in enumerate(intervals)]


def _coerce_one(value: object, name: str) -> Interval:
    if isinstance(value, Interval):
        return value
    try:
        return _coerce(value, 0)
    except TypeError as exc:
        raise TypeError(f"{name} must be an Interval or a (start, end) pair") from exc


def _merged(intervals: Iterable[Interval]) -> list[Interval]:
    result: list[Interval] = []
    for current in sorted(intervals, key=lambda iv: (iv.start, iv.end)):
        if result and current.start <= result[-1].end:
            if current.end > result[-1].end:
                result[-1] = Interval(result[-1].start, current.end)
        else:
            result.append(current)
    return result


def merge_intervals(intervals: Iterable[IntervalLike]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals.

    An empty input gives an empty tuple.
    """
    return tuple(_merged(_coerce_all(intervals, "intervals")))


def intersect_intervals(
    first: Iterable[IntervalLike], second: Iterable[IntervalLike]
) -> tuple[Interval, ...]:
    """Return the instants covered by both collections, as merged intervals."""
    a = _merged(_coerce_all(first, "first"))
    b = _merged(_coerce_all(second, "second"))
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
    base: Iterable[IntervalLike], remove: Iterable[IntervalLike]
) -> tuple[Interval, ...]:
    """Return the instants of ``base`` not covered by ``remove``."""
    minuend = _merged(_coerce_all(base, "base"))
    subtrahend = _merged(_coerce_all(remove, "remove"))
    result: list[Interval] = []
    j = 0
    for piece in minuend:
        cursor = piece.start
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
    return tuple(result)


def find_gaps(
    intervals: Iterable[IntervalLike], window: IntervalLike
) -> tuple[Interval, ...]:
    """Return the parts of ``window`` that no interval covers, in order."""
    span = _coerce_one(window, "window")
    return subtract_intervals([span], intervals)


def total_duration(intervals: Iterable[IntervalLike]) -> timedelta:
    """Return the total time covered by the union of ``intervals``.

    Overlapping and touching intervals are counted once.  No intervals gives
    a zero duration.
    """
    total = timedelta(0)
    for interval in merge_intervals(intervals):
        total += interval.duration
    return total
