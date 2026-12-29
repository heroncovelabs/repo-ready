"""Exact operations on half-open intervals whose endpoints are UTC datetimes.

Intervals include their start and exclude their end.  Inputs may be
:class:`Interval` objects or two-item tuples/lists of UTC ``datetime`` values.
All public operations return deterministic, chronologically ordered results.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable, TypeAlias

__all__ = [
    "Interval",
    "IntervalInput",
    "merge_intervals",
    "intersect_intervals",
    "subtract_intervals",
    "gaps",
    "total_duration",
]


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open ``[start, end)`` interval with UTC datetime endpoints.

    Empty intervals are valid and have zero duration.  Reversed endpoints,
    naive datetimes, and datetimes with a non-zero UTC offset are rejected.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        _validate_datetime(self.start, "start")
        _validate_datetime(self.end, "end")
        if self.end < self.start:
            raise ValueError("interval end must not be before its start")

    @property
    def duration(self) -> timedelta:
        """Return the exact elapsed duration of this interval."""
        return self.end - self.start

IntervalInput: TypeAlias = Interval | tuple[datetime, datetime] | list[datetime]


def merge_intervals(intervals: Iterable[IntervalInput]) -> list[Interval]:
    """Return the union of intervals, merging overlaps and touching edges."""
    items = _read_intervals(intervals, "intervals")
    items = [item for item in items if item.start < item.end]
    items.sort(key=lambda item: (item.start, item.end))
    merged: list[Interval] = []
    for item in items:
        if not merged or item.start > merged[-1].end:
            merged.append(item)
        elif item.end > merged[-1].end:
            merged[-1] = Interval(merged[-1].start, item.end)
    return merged


def intersect_intervals(
    left: Iterable[IntervalInput], right: Iterable[IntervalInput]
) -> list[Interval]:
    """Return the (merged) intersection of two interval collections."""
    # Read both inputs completely before calculating, so malformed records in
    # either collection are never hidden by an empty or disjoint other side.
    a = merge_intervals(_read_intervals(left, "left"))
    b = merge_intervals(_read_intervals(right, "right"))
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
    return result


def subtract_intervals(
    intervals: Iterable[IntervalInput], exclusions: Iterable[IntervalInput]
) -> list[Interval]:
    """Remove the union of ``exclusions`` from the union of ``intervals``."""
    sources = merge_intervals(_read_intervals(intervals, "intervals"))
    removed = merge_intervals(_read_intervals(exclusions, "exclusions"))
    result: list[Interval] = []
    j = 0
    for source in sources:
        cursor = source.start
        while j < len(removed) and removed[j].end <= cursor:
            j += 1
        k = j
        while k < len(removed) and removed[k].start < source.end:
            exclusion = removed[k]
            if exclusion.start > cursor:
                result.append(Interval(cursor, min(exclusion.start, source.end)))
            cursor = max(cursor, exclusion.end)
            if cursor >= source.end:
                break
            k += 1
        if cursor < source.end:
            result.append(Interval(cursor, source.end))
    return result


def gaps(
    intervals: Iterable[IntervalInput], bounds: IntervalInput | None = None
) -> list[Interval]:
    """Report uncovered intervals between inputs, optionally within ``bounds``.

    Without bounds, only gaps between the earliest and latest covered points
    are reported. With bounds, gaps also include uncovered leading/trailing
    portions of that window; intervals outside the window are ignored.
    """
    items = merge_intervals(_read_intervals(intervals, "intervals"))
    if bounds is None:
        return [Interval(first.end, second.start)
                for first, second in zip(items, items[1:])]
    window = _coerce_interval(bounds, "bounds")
    clipped = []
    for item in items:
        start = max(item.start, window.start)
        end = min(item.end, window.end)
        if start < end:
            clipped.append(Interval(start, end))
    clipped = merge_intervals(clipped)
    result: list[Interval] = []
    cursor = window.start
    for item in clipped:
        if cursor < item.start:
            result.append(Interval(cursor, item.start))
        cursor = max(cursor, item.end)
    if cursor < window.end:
        result.append(Interval(cursor, window.end))
    return result


def total_duration(intervals: Iterable[IntervalInput]) -> timedelta:
    """Return the exact duration of the union (not the sum with overlaps)."""
    return sum((item.duration for item in merge_intervals(intervals)), timedelta())


def _validate_datetime(value: object, field: str) -> None:
    if type(value) is not datetime:
        raise ValueError(f"{field} must be a datetime")
    try:
        offset = value.utcoffset()  # type: ignore[union-attr]
    except Exception as exc:
        raise ValueError(f"{field} must be a valid UTC datetime") from exc
    if offset != timedelta(0):
        raise ValueError(f"{field} must be timezone-aware UTC")


def _coerce_interval(value: object, field: str) -> Interval:
    if isinstance(value, Interval):
        return value
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{field} must be an Interval or a two-item endpoint pair")
    try:
        return Interval(value[0], value[1])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} contains an invalid interval") from exc


def _read_intervals(values: object, field: str) -> list[Interval]:
    if values is None:
        raise ValueError(f"{field} must be an iterable of intervals")
    try:
        iterator = iter(values)  # type: ignore[arg-type]
    except Exception as exc:
        raise ValueError(f"{field} must be an iterable of intervals") from exc
    result: list[Interval] = []
    try:
        for index, value in enumerate(iterator):
            result.append(_coerce_interval(value, f"{field}[{index}]"))
    except Exception as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(field):
            raise
        raise ValueError(f"{field} contains an invalid interval") from exc
    return result
