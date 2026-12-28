"""Set operations on half-open UTC timestamp intervals (variant d28f-089).

An :class:`Interval` covers ``[start, end)``: ``start`` is included, ``end`` is
not, so ``[09:00, 10:00)`` and ``[10:00, 11:00)`` touch without overlapping and
merge into ``[09:00, 11:00)``.  Both endpoints must be timezone-aware
``datetime`` values with a zero UTC offset and ``start`` must be strictly
before ``end``.

All operations accept any iterable of intervals in any order and return a
tuple of disjoint, non-touching intervals sorted by start, so output is
independent of input ordering.  :func:`parse_interval` builds intervals from
``{"start": ..., "end": ...}`` records whose values are ``datetime`` objects or
ISO 8601 strings such as ``"2024-01-01T09:00:00Z"``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

ZERO = timedelta(0)


class IntervalError(ValueError):
    """Raised when an interval or interval record is malformed."""


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _require_utc(self.start, "start"))
        object.__setattr__(self, "end", _require_utc(self.end, "end"))
        if self.start >= self.end:
            raise IntervalError("interval start must be before end")

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeReport:
    """Result of :func:`summarize`.

    ``gaps`` are the uncovered stretches between consecutive ``merged``
    intervals; ``span`` runs from the earliest start to the latest end and is
    ``None`` when there were no input intervals.
    """

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    span: Interval | None
    input_count: int
    covered: timedelta
    gap_total: timedelta


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"interval {field} must be a datetime")
    if value.tzinfo is None or value.utcoffset() != ZERO:
        raise IntervalError(f"interval {field} must be timezone-aware UTC")
    return value.astimezone(timezone.utc)


def _parse_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            raise IntervalError(f"interval {field} is not an ISO 8601 timestamp") from None
    return _require_utc(value, field)


def parse_interval(record: Mapping[str, Any]) -> Interval:
    """Build an :class:`Interval` from a ``{"start": ..., "end": ...}`` record."""
    if not isinstance(record, Mapping):
        raise IntervalError("interval record must be a mapping")
    for field in ("start", "end"):
        if field not in record:
            raise IntervalError(f"interval record is missing {field!r}")
    return Interval(
        _parse_timestamp(record["start"], "start"),
        _parse_timestamp(record["end"], "end"),
    )


def _sorted(intervals: Iterable[Interval]) -> list[Interval]:
    items = list(intervals)
    for item in items:
        if not isinstance(item, Interval):
            raise TypeError("expected Interval instances")
    return sorted(items)


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Coalesce overlapping and touching intervals."""
    merged: list[Interval] = []
    for item in _sorted(intervals):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def find_gaps(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the uncovered stretches between the merged ``intervals``."""
    merged = merge_intervals(intervals)
    return tuple(Interval(a.end, b.start) for a, b in zip(merged, merged[1:]))


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``."""
    a, b = merge_intervals(left), merge_intervals(right)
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


def subtract_intervals(
    base: Iterable[Interval], removed: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by ``base`` but not by ``removed``."""
    cuts = merge_intervals(removed)
    result: list[Interval] = []
    j = 0
    for item in merge_intervals(base):
        while j < len(cuts) and cuts[j].end <= item.start:
            j += 1
        cursor = item.start
        k = j
        while k < len(cuts) and cuts[k].start < item.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the length of the union of ``intervals``; overlaps count once."""
    return sum((item.duration for item in merge_intervals(intervals)), ZERO)


def summarize(intervals: Iterable[Interval]) -> MergeReport:
    """Merge ``intervals`` and report gaps and duration totals."""
    items = _sorted(intervals)
    merged = merge_intervals(items)
    gaps = find_gaps(merged)
    span = Interval(merged[0].start, merged[-1].end) if merged else None
    return MergeReport(
        merged=merged,
        gaps=gaps,
        span=span,
        input_count=len(items),
        covered=total_duration(merged),
        gap_total=total_duration(gaps),
    )
