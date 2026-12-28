"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library (variant d28f-039).

An :class:`Interval` covers the half-open range ``[start, end)`` of UTC
instants.  Both bounds must be timezone-aware :class:`datetime.datetime`
values; they are normalised to UTC on construction, so equal instants written
in different offsets compare equal.  ``start == end`` is a valid, empty
interval; ``start > end`` is malformed and rejected.

Public functions accept any iterable of :class:`Interval` objects and return
tuples sorted by ``(start, end)``:

- :func:`merge_intervals`: union, coalescing overlapping and touching ranges
  (``[a, b)`` and ``[b, c)`` become ``[a, c)``); empty intervals are dropped.
- :func:`intersect_intervals`: the instants covered by both inputs.
- :func:`subtract_intervals`: the instants in the first input not covered by
  the second.
- :func:`find_gaps`: the uncovered parts of a window, i.e. the gaps.
- :func:`total_duration`: the summed length of the merged union.

Invalid arguments raise :class:`TypeError` (wrong type) or :class:`ValueError`
(naive or out-of-range timestamp, reversed bounds).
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


def _to_utc(name: str, value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is out of range for UTC") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC range ``[start, end)``.

    ``start`` and ``end`` are normalised to UTC.  Raises :class:`TypeError`
    for non-datetime bounds and :class:`ValueError` for naive bounds or when
    ``start > end``.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc("start", self.start)
        end = _to_utc("end", self.end)
        if start > end:
            raise ValueError("start must not be after end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval; zero for an empty interval."""
        return self.end - self.start

    @property
    def is_empty(self) -> bool:
        return self.start == self.end


def _coerce(name: str, intervals: Iterable[Interval]) -> list[Interval]:
    if isinstance(intervals, (str, bytes, bytearray)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval objects")
    result: list[Interval] = []
    for item in intervals:
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name} must contain only Interval objects, not {type(item).__name__}"
            )
        result.append(item)
    return result


def _merged(intervals: list[Interval]) -> list[Interval]:
    """Coalesce already-validated intervals into sorted, disjoint, non-empty ones."""
    spans = sorted((i.start, i.end) for i in intervals if not i.is_empty)
    merged: list[list[datetime]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return [Interval(s, e) for s, e in merged]


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals."""
    return tuple(_merged(_coerce("intervals", intervals)))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants covered by both ``first`` and ``second``."""
    a = _merged(_coerce("first", first))
    b = _merged(_coerce("second", second))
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
    base: Iterable[Interval], remove: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants covered by ``base`` but not by ``remove``."""
    a = _merged(_coerce("base", base))
    b = _merged(_coerce("remove", remove))
    result: list[Interval] = []
    j = 0
    for piece in a:
        cursor = piece.start
        # Skip removal ranges that end before this piece starts.
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < piece.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            k += 1
        if cursor < piece.end:
            result.append(Interval(cursor, piece.end))
    return tuple(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> tuple[Interval, ...]:
    """Return the parts of ``window`` not covered by any of ``intervals``."""
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval, not {type(window).__name__}")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total length of the union of ``intervals`` (overlaps counted once)."""
    total = timedelta(0)
    for piece in _merged(_coerce("intervals", intervals)):
        total += piece.duration
    return total
