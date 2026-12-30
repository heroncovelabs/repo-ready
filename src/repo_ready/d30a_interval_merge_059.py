"""Merge, intersect and subtract half-open UTC timestamp intervals (d30a-059).

Pure standard library.  An :class:`Interval` covers ``[start, end)``: the
start instant is included and the end instant is excluded, so two intervals
that touch (``a.end == b.start``) do not overlap and merge into one.

Every timestamp must be a timezone-aware :class:`datetime.datetime`; it is
normalised to UTC.  Naive datetimes, non-datetime values and empty or
reversed intervals (``start >= end``) are rejected with a clear error.

Public API:

- :func:`merge_intervals`: the canonical union, sorted and non-touching.
- :func:`intersect_intervals`: the instants covered by both inputs.
- :func:`subtract_intervals`: the instants covered by the first input only.
- :func:`find_gaps`: the uncovered parts of a window, with exact bounds.
- :func:`total_duration`: the exact covered time, as a :class:`timedelta`.

All results are tuples of :class:`Interval` sorted by ``(start, end)``, so the
output is deterministic regardless of the input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "merge_intervals",
    "intersect_intervals",
    "subtract_intervals",
    "find_gaps",
    "total_duration",
]


def _to_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} is out of the supported UTC range") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise ValueError("start must be strictly before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


def _check_intervals(values: object, name: str) -> tuple[Interval, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(
        values, Iterable
    ):
        raise TypeError(f"{name} must be an iterable of Interval")
    result = []
    for index, item in enumerate(values):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, got {type(item).__name__}"
            )
        result.append(item)
    return tuple(result)


def _check_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, got {type(value).__name__}")
    return value


def _merge(intervals: Iterable[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for current in sorted(intervals):
        if merged and current.start <= merged[-1].end:
            if current.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, current.end)
        else:
            merged.append(current)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, non-touching intervals.

    Overlapping and touching intervals are combined.  An empty input gives an
    empty tuple.
    """
    return tuple(_merge(_check_intervals(intervals, "intervals")))


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants covered by both ``left`` and ``right``."""
    a = _merge(_check_intervals(left, "left"))
    b = _merge(_check_intervals(right, "right"))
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
    minuend: Iterable[Interval], subtrahend: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants covered by ``minuend`` but not by ``subtrahend``."""
    a = _merge(_check_intervals(minuend, "minuend"))
    b = _merge(_check_intervals(subtrahend, "subtrahend"))
    result: list[Interval] = []
    j = 0
    for piece in a:
        cursor = piece.start
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < piece.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            if cursor >= piece.end:
                break
            k += 1
        if cursor < piece.end:
            result.append(Interval(cursor, piece.end))
    return tuple(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> tuple[Interval, ...]:
    """Return the parts of ``window`` that no interval in ``intervals`` covers."""
    _check_interval(window, "window")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the exact total time covered by ``intervals``, counting overlaps once."""
    merged = _merge(_check_intervals(intervals, "intervals"))
    total = timedelta(0)
    for item in merged:
        total += item.duration
    return total
