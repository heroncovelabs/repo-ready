"""Half-open UTC timestamp interval utilities (variant d29a-049).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[0, 5)`` and ``[5, 9)`` are adjacent and merge into
``[0, 9)``.  Both bounds must be timezone-aware datetimes; they are normalised
to UTC on construction, and ``start`` must be strictly earlier than ``end``.

The public functions return tuples of intervals sorted by start time with no
overlaps or adjacency, so identical inputs always give identical outputs:

* :func:`merge_intervals` - union of the inputs.
* :func:`intersect_intervals` - parts covered by both inputs.
* :func:`subtract_intervals` - parts of the first input not covered by the second.
* :func:`find_gaps` - parts of a window not covered by any input interval.
* :func:`total_duration` - exact total covered time of the union.

Malformed arguments raise :class:`TypeError` (wrong type) or
:class:`ValueError` (right type, invalid value).  Only the standard library is
used.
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
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} cannot be converted to UTC: {exc}") from exc


@dataclass(frozen=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if not start < end:
            raise ValueError("start must be strictly before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


def _coerce_intervals(values: object, name: str) -> tuple[Interval, ...]:
    if values is None or isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable of Interval objects")
    if isinstance(values, Interval):
        raise TypeError(f"{name} must be an iterable of Interval objects, not one Interval")
    try:
        items: Iterable[object] = iter(values)  # type: ignore[call-overload]
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of Interval objects") from exc
    result = []
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, not {type(item).__name__}"
            )
        result.append(item)
    return tuple(result)


def _require_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, not {type(value).__name__}")
    return value


def _merged(intervals: tuple[Interval, ...]) -> list[Interval]:
    """Sort and coalesce overlapping or adjacent intervals."""
    merged: list[Interval] = []
    for iv in sorted(intervals, key=lambda i: (i.start, i.end)):
        if merged and iv.start <= merged[-1].end:
            if iv.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, iv.end)
        else:
            merged.append(iv)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-adjacent intervals."""
    return tuple(_merged(_coerce_intervals(intervals, "intervals")))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by both ``first`` and ``second``."""
    a = _merged(_coerce_intervals(first, "first"))
    b = _merged(_coerce_intervals(second, "second"))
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
    """Return the time covered by ``minuend`` but not by ``subtrahend``."""
    a = _merged(_coerce_intervals(minuend, "minuend"))
    b = _merged(_coerce_intervals(subtrahend, "subtrahend"))
    result: list[Interval] = []
    for iv in a:
        cursor = iv.start
        for cut in b:
            if cut.end <= cursor:
                continue
            if cut.start >= iv.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= iv.end:
                break
        if cursor < iv.end:
            result.append(Interval(cursor, iv.end))
    return tuple(result)


def find_gaps(window: Interval, intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the parts of ``window`` not covered by any of ``intervals``."""
    _require_interval(window, "window")
    covered = intersect_intervals(_coerce_intervals(intervals, "intervals"), (window,))
    return subtract_intervals((window,), covered)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the exact total time covered by the union of ``intervals``."""
    total = timedelta(0)
    for iv in merge_intervals(intervals):
        total += iv.duration
    return total
