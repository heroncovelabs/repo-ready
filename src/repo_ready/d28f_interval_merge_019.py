"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library (variant d28f-019).  An :class:`Interval` covers
``[start, end)``: it contains ``start`` but not ``end``.  Both bounds must be
timezone-aware datetimes with a zero UTC offset and ``start`` must be strictly
before ``end``; empty or inverted intervals are rejected.

- :func:`parse_interval` builds an interval from a ``{"start", "end"}``
  mapping of ISO 8601 strings or datetimes;
- :func:`merge_intervals` returns the sorted union, joining overlapping and
  touching intervals (``[a, b)`` and ``[b, c)`` become ``[a, c)``);
- :func:`find_gaps` returns the uncovered stretches between merged intervals;
- :func:`intersect_intervals` and :func:`subtract_intervals` combine two
  interval sets;
- :func:`summarize_intervals` reports the merged union, its gaps and the
  exact covered and gap durations.

Every function accepts intervals in any order and returns merged, disjoint
intervals sorted by start, so the output is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalReport",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "subtract_intervals",
    "summarize_intervals",
    "total_duration",
]

_ZERO = timedelta(0)


def _validate_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {value!r}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{field} must be timezone-aware UTC, got naive {value!r}")
    if offset != _ZERO:
        raise ValueError(f"{field} must have a zero UTC offset, got {offset}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open ``[start, end)`` interval of UTC datetimes."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _validate_utc(self.start, "start")
        end = _validate_utc(self.end, "end")
        if start >= end:
            raise ValueError(f"start must be before end, got [{start}, {end})")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class IntervalReport:
    """The merged union of some intervals with its gaps and durations."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta


def _parse_bound(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError(f"{field} is not a valid ISO datetime: {value!r}") from None
    return _validate_utc(value, field)


def parse_interval(record: Mapping[str, object]) -> Interval:
    """Build an :class:`Interval` from a mapping with ``start`` and ``end``."""
    if not isinstance(record, Mapping):
        raise TypeError(f"interval record must be a mapping, got {record!r}")
    missing = [key for key in ("start", "end") if key not in record]
    if missing:
        raise ValueError(f"interval record is missing {', '.join(missing)}: {record!r}")
    return Interval(_parse_bound(record["start"], "start"), _parse_bound(record["end"], "end"))


def _checked(intervals: Iterable[Interval]) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)):
        raise TypeError("intervals must be an iterable of Interval objects")
    items = list(intervals)
    for item in items:
        if not isinstance(item, Interval):
            raise TypeError(f"expected an Interval, got {item!r}")
    return items


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals."""
    merged: list[Interval] = []
    for item in sorted(_checked(intervals)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def find_gaps(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the uncovered stretches between the merged ``intervals``."""
    merged = merge_intervals(intervals)
    return [Interval(left.end, right.start) for left, right in zip(merged, merged[1:])]


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the exact time covered by ``intervals``, counting overlaps once."""
    return sum((item.duration for item in merge_intervals(intervals)), _ZERO)


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> list[Interval]:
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
    return result


def subtract_intervals(
    base: Iterable[Interval], removed: Iterable[Interval]
) -> list[Interval]:
    """Return the time covered by ``base`` but not by ``removed``."""
    cuts = merge_intervals(removed)
    result: list[Interval] = []
    for item in merge_intervals(base):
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
    return result


def summarize_intervals(intervals: Iterable[Interval]) -> IntervalReport:
    """Merge ``intervals`` and report the gaps and exact duration totals."""
    merged = merge_intervals(intervals)
    gaps = find_gaps(merged)
    return IntervalReport(
        merged=tuple(merged),
        gaps=tuple(gaps),
        covered=sum((item.duration for item in merged), _ZERO),
        gap_total=sum((gap.duration for gap in gaps), _ZERO),
    )
