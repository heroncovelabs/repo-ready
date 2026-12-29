"""Half-open UTC timestamp interval utilities (variant d29a-209).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[a, b)`` and ``[b, c)`` touch without overlapping.  Both
endpoints must be timezone-aware ``datetime`` values and ``start`` must be
strictly earlier than ``end``; they are normalised to UTC on construction.

Public functions accept iterables of :class:`Interval` instances only and
return tuples sorted ascending by ``(start, end)``, so output is deterministic
for any input order:

* :func:`merge_intervals` - union of the inputs; touching intervals coalesce.
* :func:`intersect_intervals` - the parts covered by both inputs.
* :func:`subtract_intervals` - the parts of ``minuend`` not covered by ``subtrahend``.
* :func:`find_gaps` - the parts of ``window`` not covered by any interval.
* :func:`total_duration` - summed length of the merged union.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable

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
    if value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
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
            raise ValueError("start must be strictly earlier than end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


def _as_intervals(value: object, name: str) -> tuple[Interval, ...]:
    if isinstance(value, (str, bytes, Interval)) or not isinstance(value, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval instances")
    items = tuple(value)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, not {type(item).__name__}"
            )
    return items


def _require_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, not {type(value).__name__}")
    return value


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as disjoint, non-touching intervals."""
    items = sorted(
        _as_intervals(intervals, "intervals"), key=lambda i: (i.start, i.end)
    )
    merged: list[Interval] = []
    for item in items:
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the parts covered by both ``first`` and ``second``."""
    left = merge_intervals(first)
    right = merge_intervals(second)
    result: list[Interval] = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i].start, right[j].start)
        end = min(left[i].end, right[j].end)
        if start < end:
            result.append(Interval(start, end))
        if left[i].end < right[j].end:
            i += 1
        else:
            j += 1
    return tuple(result)


def subtract_intervals(
    minuend: Iterable[Interval], subtrahend: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the parts of ``minuend`` not covered by ``subtrahend``."""
    keep = merge_intervals(minuend)
    cut = merge_intervals(subtrahend)
    result: list[Interval] = []
    for piece in keep:
        cursor = piece.start
        for hole in cut:
            if hole.end <= cursor:
                continue
            if hole.start >= piece.end:
                break
            if hole.start > cursor:
                result.append(Interval(cursor, hole.start))
            cursor = max(cursor, hole.end)
        if cursor < piece.end:
            result.append(Interval(cursor, piece.end))
    return tuple(result)


def find_gaps(intervals: Iterable[Interval], window: Interval) -> tuple[Interval, ...]:
    """Return the uncovered parts of ``window`` not covered by ``intervals``."""
    _require_interval(window, "window")
    return subtract_intervals((window,), intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total length of the union of ``intervals`` (overlaps count once)."""
    total = timedelta(0)
    for item in merge_intervals(intervals):
        total += item.duration
    return total
