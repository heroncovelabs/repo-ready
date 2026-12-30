"""Half-open UTC timestamp interval algebra (variant d30a-009).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[a, b)`` and ``[b, c)`` are adjacent and merge into
``[a, c)``.  Both bounds must be timezone-aware :class:`datetime.datetime`
values; they are normalised to UTC on construction.  Naive datetimes, plain
dates, strings and other types are rejected, as are empty or reversed
intervals (``start >= end``).

The functions :func:`merge_intervals`, :func:`intersect_intervals`,
:func:`subtract_intervals`, :func:`find_gaps` and :func:`total_duration` work on
lists or tuples of intervals.  Their results are always sorted, non-overlapping
and non-adjacent tuples, so identical input yields identical output.  Only the
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Sequence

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
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(_UTC)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is out of range when converted to UTC") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """Half-open UTC interval ``[start, end)`` with ``start < end``."""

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
        return self.end - self.start

    def overlaps(self, other: Interval) -> bool:
        """True when the two intervals share at least one instant."""
        _check_interval(other, "other")
        return self.start < other.end and other.start < self.end


def _check_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, got {type(value).__name__}")
    return value


def _check_sequence(values: object, name: str) -> tuple[Interval, ...]:
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of Interval, got {type(values).__name__}")
    for index, item in enumerate(values):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, got {type(item).__name__}"
            )
    return tuple(values)


def _normalise(intervals: Sequence[Interval]) -> list[tuple[datetime, datetime]]:
    """Sort and merge overlapping or adjacent intervals into plain bound pairs."""
    merged: list[tuple[datetime, datetime]] = []
    for item in sorted(intervals, key=lambda i: (i.start, i.end)):
        if merged and item.start <= merged[-1][1]:
            last_start, last_end = merged[-1]
            merged[-1] = (last_start, max(last_end, item.end))
        else:
            merged.append((item.start, item.end))
    return merged


def _to_intervals(pairs: Sequence[tuple[datetime, datetime]]) -> tuple[Interval, ...]:
    return tuple(Interval(start, end) for start, end in pairs)


def merge_intervals(intervals: object) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-adjacent intervals."""
    items = _check_sequence(intervals, "intervals")
    return _to_intervals(_normalise(items))


def intersect_intervals(
    left: object, right: object
) -> tuple[Interval, ...]:
    """Return the instants covered by both ``left`` and ``right``."""
    a = _normalise(_check_sequence(left, "left"))
    b = _normalise(_check_sequence(right, "right"))
    result: list[tuple[datetime, datetime]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])
        if start < end:
            result.append((start, end))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return _to_intervals(result)


def subtract_intervals(base: object, removals: object) -> tuple[Interval, ...]:
    """Return the instants covered by ``base`` but not by any of ``removals``."""
    base_pairs = _normalise(_check_sequence(base, "base"))
    removal_pairs = _normalise(_check_sequence(removals, "removals"))
    result: list[tuple[datetime, datetime]] = []
    j = 0
    for start, end in base_pairs:
        cursor = start
        # Skip removals that finish before this base interval begins.
        while j < len(removal_pairs) and removal_pairs[j][1] <= cursor:
            j += 1
        k = j
        while k < len(removal_pairs) and removal_pairs[k][0] < end:
            r_start, r_end = removal_pairs[k]
            if r_start > cursor:
                result.append((cursor, r_start))
            cursor = max(cursor, r_end)
            k += 1
        if cursor < end:
            result.append((cursor, end))
    return _to_intervals(result)


def find_gaps(intervals: object, window: object) -> tuple[Interval, ...]:
    """Return the sub-intervals of ``window`` that no interval in ``intervals`` covers."""
    _check_interval(window, "window")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: object) -> timedelta:
    """Return the total length of the union of ``intervals`` (overlaps counted once)."""
    merged = merge_intervals(intervals)
    return sum((item.duration for item in merged), timedelta())
