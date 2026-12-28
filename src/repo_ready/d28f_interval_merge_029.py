"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d28f-029).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is not, so ``[a, b)`` and ``[b, c)`` touch without overlapping and merge into
``[a, c)``.  Both bounds must be timezone-aware :class:`~datetime.datetime`
values with a zero UTC offset, and ``start`` must be strictly before ``end``.

Every set operation accepts any iterable of intervals, normalises it to a
sorted tuple of disjoint, non-touching intervals and returns results in
ascending order, so output never depends on input ordering.  Invalid input
raises :class:`IntervalError` (a :class:`ValueError`) without echoing values.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

_ZERO = timedelta(0)


class IntervalError(ValueError):
    """Raised when an interval or interval record is malformed."""


def _validate_bound(value: Any, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{name} must be a datetime")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{name} must be timezone-aware")
    if offset != _ZERO:
        raise IntervalError(f"{name} must be in UTC")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _validate_bound(self.start, "start")
        end = _validate_bound(self.end, "end")
        if start >= end:
            raise IntervalError("start must be strictly before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeReport:
    """Result of :func:`summarize`.

    ``merged`` and ``gaps`` are sorted ascending; ``gaps`` lists the uncovered
    stretches strictly between merged intervals (or within ``window``).
    """

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta


def _parse_bound(value: Any, name: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            raise IntervalError(f"{name} is not an ISO-8601 timestamp") from None
    return _validate_bound(value, name)


def parse_interval(record: Mapping[str, Any]) -> Interval:
    """Build an :class:`Interval` from a ``{"start": ..., "end": ...}`` record.

    Bounds may be datetimes or ISO-8601 strings carrying a UTC offset
    (``Z`` or ``+00:00``).  Extra keys are rejected.
    """
    if not isinstance(record, Mapping):
        raise IntervalError("record must be a mapping")
    if set(record) != {"start", "end"}:
        raise IntervalError("record must have exactly the keys 'start' and 'end'")
    return Interval(_parse_bound(record["start"], "start"), _parse_bound(record["end"], "end"))


def _collect(intervals: Iterable[Interval]) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)) or not isinstance(intervals, Iterable):
        raise IntervalError("intervals must be an iterable of Interval")
    items = list(intervals)
    for item in items:
        if not isinstance(item, Interval):
            raise IntervalError("intervals must contain only Interval instances")
    return items


def _merge_valid(items: list[Interval]) -> tuple[Interval, ...]:
    merged: list[Interval] = []
    for item in sorted(items):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def merge(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Coalesce overlapping and touching intervals into a sorted disjoint tuple."""
    return _merge_valid(_collect(intervals))


def intersect(left: Iterable[Interval], right: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the instants covered by both ``left`` and ``right``."""
    a, b = merge(left), merge(right)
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
    return tuple(result)


def subtract(base: Iterable[Interval], removed: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the instants covered by ``base`` but not by ``removed``."""
    cuts = merge(removed)
    result: list[Interval] = []
    for item in merge(base):
        cursor = item.start
        for cut in cuts:
            if cut.end <= cursor:
                continue
            if cut.start >= item.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= item.end:
                break
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)


def gaps(intervals: Iterable[Interval], window: Interval | None = None) -> tuple[Interval, ...]:
    """Return the uncovered stretches, sorted ascending.

    Without ``window`` only gaps strictly between merged intervals are
    reported.  With ``window`` the result is ``window`` minus the coverage,
    including any leading and trailing gaps inside the window.
    """
    if window is not None:
        if not isinstance(window, Interval):
            raise IntervalError("window must be an Interval")
        return subtract([window], intervals)
    merged = merge(intervals)
    return tuple(Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:]))


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total time covered, counting overlapping instants once."""
    return sum((item.duration for item in merge(intervals)), _ZERO)


def summarize(intervals: Iterable[Interval], window: Interval | None = None) -> MergeReport:
    """Merge ``intervals`` and report gaps plus covered/uncovered totals.

    With ``window`` coverage is clipped to the window first.
    """
    merged = merge(intervals)
    if window is not None:
        if not isinstance(window, Interval):
            raise IntervalError("window must be an Interval")
        merged = intersect(merged, [window])
    found = gaps(merged, window)
    return MergeReport(
        merged=merged,
        gaps=found,
        covered=total_duration(merged),
        uncovered=sum((gap.duration for gap in found), _ZERO),
    )
