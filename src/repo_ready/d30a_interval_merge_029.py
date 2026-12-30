"""Half-open UTC timestamp interval algebra (variant d30a-029).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[a, b)`` and ``[b, c)`` touch but do not overlap.  Both
bounds must be timezone-aware :class:`datetime.datetime` values; they are
normalised to UTC.  Naive datetimes, non-datetime values and empty or reversed
intervals (``start >= end``) are rejected with ``TypeError`` or ``ValueError``.

The module offers:

* :func:`merge_intervals` - union of intervals as sorted, disjoint, non-touching
  intervals.
* :func:`intersect_intervals` - the parts covered by both inputs.
* :func:`subtract_intervals` - the parts of the first input not covered by the
  second.
* :func:`find_gaps` - the parts of a window not covered by any interval.
* :func:`total_duration` - the summed length of the union.

Every function returns results sorted by ``start`` and never empty intervals,
so output is deterministic and independent of input order.  Only the standard
library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List, Tuple

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]


def _check_datetime(name: str, value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open interval ``[start, end)`` in UTC."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _check_datetime("start", self.start)
        end = _check_datetime("end", self.end)
        if start >= end:
            raise ValueError("start must be strictly before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start


def _as_intervals(name: str, values: object) -> List[Interval]:
    if isinstance(values, (str, bytes, bytearray, Interval)) or not isinstance(
        values, Iterable
    ):
        raise TypeError(f"{name} must be an iterable of Interval objects")
    result: List[Interval] = []
    for item in values:
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name} must contain only Interval objects, "
                f"got {type(item).__name__}"
            )
        result.append(item)
    return result


def _merge_sorted(items: Sequence[Interval]) -> List[Interval]:
    """Merge already-validated intervals; touching intervals are joined."""
    merged: List[Interval] = []
    for item in sorted(items, key=lambda iv: (iv.start, iv.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> Tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching parts.

    An empty input yields an empty tuple.
    """
    return tuple(_merge_sorted(_as_intervals("intervals", intervals)))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> Tuple[Interval, ...]:
    """Return the parts covered by both ``first`` and ``second``."""
    a = _merge_sorted(_as_intervals("first", first))
    b = _merge_sorted(_as_intervals("second", second))
    result: List[Interval] = []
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
    first: Iterable[Interval], second: Iterable[Interval]
) -> Tuple[Interval, ...]:
    """Return the parts covered by ``first`` but not by ``second``."""
    a = _merge_sorted(_as_intervals("first", first))
    b = _merge_sorted(_as_intervals("second", second))
    result: List[Interval] = []
    j = 0
    for item in a:
        cursor = item.start
        # Skip subtrahend intervals that end before this item begins.
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < item.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            if cursor >= item.end:
                break
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> Tuple[Interval, ...]:
    """Return the parts of ``window`` that no interval in ``intervals`` covers."""
    if not isinstance(window, Interval):
        raise TypeError(
            f"window must be an Interval, got {type(window).__name__}"
        )
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total length of the union of ``intervals``.

    Overlapping and touching intervals are counted once; an empty input gives
    ``timedelta(0)``.
    """
    merged = _merge_sorted(_as_intervals("intervals", intervals))
    total = timedelta(0)
    for item in merged:
        total += item.duration
    return total
