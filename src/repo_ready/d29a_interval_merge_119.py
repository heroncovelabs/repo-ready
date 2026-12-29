"""Merge, intersect and subtract half-open UTC timestamp intervals (d29a-119).

Pure standard library.  An :class:`Interval` covers ``[start, end)``: ``start``
is included and ``end`` is excluded, so ``[a, b)`` and ``[b, c)`` touch but do
not overlap.  Both bounds are timezone-aware datetimes; they are normalised to
UTC on construction.  Naive datetimes are rejected because their meaning
depends on the machine's local zone.

Public functions take any iterable of intervals.  Each element must be an
:class:`Interval`, or a two-item ``(start, end)`` pair whose items are
timezone-aware datetimes or ISO 8601 strings with an offset.  Results are
returned as tuples of :class:`Interval` sorted by ``start`` and never overlap
or touch.

Errors:

- :class:`TypeError` when an argument has the wrong type (``None`` where an
  interval is required, a string or mapping used as the collection, a number
  as a bound);
- :class:`ValueError` (:class:`IntervalError`) when a value is wrong: naive
  datetimes, unparsable strings, an empty or reversed interval, or a timestamp
  that cannot be represented in UTC.

Only the ``window`` argument of :func:`find_gaps` accepts ``None``, meaning
"no window"; ``None`` anywhere else is a :class:`TypeError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Union

__all__ = [
    "Interval",
    "IntervalError",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]


class IntervalError(ValueError):
    """A timestamp or interval value is invalid."""


def _to_utc(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise IntervalError(f"{field} is not an ISO 8601 timestamp: {value!r}") from None
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise TypeError(f"{field} must be a datetime or ISO string, got {type(value).__name__}")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise IntervalError(f"{field} must be timezone-aware: {value!r}")
    try:
        return parsed.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        raise IntervalError(f"{field} cannot be represented in UTC: {value!r}") from None


@dataclass(frozen=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise IntervalError(f"interval must satisfy start < end, got {start.isoformat()} .. {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


IntervalLike = Union[Interval, tuple[object, object]]


def _coerce(item: object) -> Interval:
    if isinstance(item, Interval):
        return item
    if isinstance(item, tuple) and len(item) == 2:
        return Interval(item[0], item[1])  # type: ignore[arg-type]
    raise TypeError(f"interval must be an Interval or a (start, end) pair, got {type(item).__name__}")


def _coerce_all(intervals: object, field: str) -> list[Interval]:
    if intervals is None:
        raise TypeError(f"{field} must be an iterable of intervals, not None")
    if isinstance(intervals, (str, bytes, bytearray, Mapping, Interval)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{field} must be an iterable of intervals, got {type(intervals).__name__}")
    return [_coerce(item) for item in intervals]


def _normalise(intervals: list[Interval]) -> list[Interval]:
    """Sort and merge overlapping or touching intervals."""
    merged: list[Interval] = []
    for item in sorted(intervals, key=lambda i: (i.start, i.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge_intervals(intervals: Iterable[IntervalLike]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals.

    Empty input gives an empty tuple.
    """
    return tuple(_normalise(_coerce_all(intervals, "intervals")))


def intersect_intervals(
    first: Iterable[IntervalLike], second: Iterable[IntervalLike]
) -> tuple[Interval, ...]:
    """Return the parts covered by both collections."""
    a = _normalise(_coerce_all(first, "first"))
    b = _normalise(_coerce_all(second, "second"))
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
    base: Iterable[IntervalLike], removals: Iterable[IntervalLike]
) -> tuple[Interval, ...]:
    """Return the parts of ``base`` not covered by ``removals``."""
    left = _normalise(_coerce_all(base, "base"))
    cuts = _normalise(_coerce_all(removals, "removals"))
    result: list[Interval] = []
    j = 0
    for item in left:
        cursor = item.start
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < item.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            if cursor >= item.end:
                break
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)


def find_gaps(
    intervals: Iterable[IntervalLike], window: IntervalLike | None = None
) -> tuple[Interval, ...]:
    """Report the uncovered parts of ``window``, or the holes between intervals.

    With ``window=None`` only gaps between the first start and the last end are
    reported.  With a window, every uncovered part of the window is reported,
    including any before the first interval or after the last.
    """
    covered = _coerce_all(intervals, "intervals")
    if window is None:
        merged = _normalise(covered)
        return tuple(
            Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])
        )
    return subtract_intervals([_coerce(window)], covered)


def total_duration(intervals: Iterable[IntervalLike]) -> timedelta:
    """Return the total time covered, counting overlaps only once."""
    return sum((item.duration for item in merge_intervals(intervals)), timedelta(0))
