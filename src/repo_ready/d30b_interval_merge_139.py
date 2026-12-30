"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: the start
instant is included and the end instant is excluded, so ``[a, b)`` and
``[b, c)`` are adjacent and merge into ``[a, c)``.

Every timestamp is normalised to UTC.  Timestamps must be timezone-aware
``datetime`` objects or ISO-8601 strings that carry an explicit offset; naive
values are rejected because their meaning is ambiguous.  An interval must be
non-empty (``start < end``).

Public functions:

- :func:`merge_intervals`: sorted, coalesced, non-overlapping intervals.
- :func:`intersect_intervals`: the instants covered by both inputs.
- :func:`subtract_intervals`: the instants of the first input not in the second.
- :func:`find_gaps`: the instants inside ``window`` not covered by ``intervals``.
- :func:`total_duration`: summed length of the merged coverage.

All results are sorted by start and are deterministic for any input order.
Wrong types raise :class:`TypeError`; invalid values raise :class:`ValueError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Union

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]

TimestampLike = Union[datetime, str]


def _to_utc(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field} is not an ISO-8601 timestamp: {value!r}") from exc
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise TypeError(
            f"{field} must be a datetime or ISO-8601 str, not {type(value).__name__}"
        )
    if parsed.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware, got naive {parsed!r}")
    try:
        return parsed.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError(f"{field} is out of the representable UTC range") from exc


@dataclass(frozen=True)
class Interval:
    """A half-open, non-empty UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise ValueError(f"interval must be non-empty: start {start.isoformat()} >= end {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


def _coerce_intervals(intervals: object, name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, bytearray)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval, not {type(intervals).__name__}")
    result: list[Interval] = []
    for index, item in enumerate(intervals):
        if not isinstance(item, Interval):
            raise TypeError(f"{name}[{index}] must be an Interval, not {type(item).__name__}")
        result.append(item)
    return result


def _check_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, not {type(value).__name__}")
    return value


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the coverage of ``intervals`` as sorted, disjoint, non-adjacent intervals."""
    items = sorted(_coerce_intervals(intervals, "intervals"), key=lambda i: (i.start, i.end))
    merged: list[Interval] = []
    for item in items:
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> list[Interval]:
    """Return the instants covered by both ``first`` and ``second``."""
    a = merge_intervals(first)
    b = merge_intervals(second)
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
    return result


def subtract_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> list[Interval]:
    """Return the instants covered by ``first`` but not by ``second``."""
    a = merge_intervals(first)
    b = merge_intervals(second)
    result: list[Interval] = []
    j = 0
    for item in a:
        cursor = item.start
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < item.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            if b[k].end > cursor:
                cursor = b[k].end
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return result


def find_gaps(intervals: Iterable[Interval], window: Interval) -> list[Interval]:
    """Return the parts of ``window`` that no interval in ``intervals`` covers."""
    _check_interval(window, "window")
    return subtract_intervals([window], intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total length of the merged coverage of ``intervals``."""
    return sum((item.duration for item in merge_intervals(intervals)), timedelta())
