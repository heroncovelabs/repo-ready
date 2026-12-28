"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: it
contains ``start`` but not ``end``, so ``[a, b)`` and ``[b, c)`` touch without
overlapping and merge into ``[a, c)``.  Both bounds must be timezone-aware
UTC :class:`~datetime.datetime` values and ``start`` must precede ``end``;
empty intervals are rejected.

:func:`parse_intervals` builds intervals from mappings with ``start`` and
``end`` keys holding ISO 8601 strings (``Z`` or ``+00:00``) or UTC datetimes.

Every operation returns a sorted list of disjoint, non-touching intervals,
so results are deterministic regardless of input order:

- :func:`merge_intervals`: the union of the inputs;
- :func:`intersect_intervals`: the instants covered by both inputs;
- :func:`subtract_intervals`: the instants of the first input not in the second;
- :func:`find_gaps`: the uncovered stretches between the inputs, or within an
  explicit window;
- :func:`total_duration`: the covered time, counting overlaps once;
- :func:`summarize_intervals`: all of the above in one :class:`IntervalReport`.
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
    "parse_intervals",
    "subtract_intervals",
    "summarize_intervals",
    "total_duration",
]


def _check_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {value!r}")
    if value.utcoffset() != timedelta(0):
        raise ValueError(f"{field} must be a timezone-aware UTC datetime, got {value!r}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """The half-open UTC interval ``[start, end)``; ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _check_utc(self.start, "start")
        end = _check_utc(self.end, "end")
        if start >= end:
            raise ValueError(f"start must be before end, got [{start.isoformat()}, {end.isoformat()})")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class IntervalReport:
    """The union of some intervals, the gaps in it and their total durations."""

    merged: list[Interval]
    gaps: list[Interval]
    covered: timedelta
    uncovered: timedelta


def _parse_bound(value: object, field: str) -> datetime:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO 8601 string or datetime, got {value!r}")
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{field} is not a valid ISO 8601 timestamp: {value!r}") from None


def parse_interval(record: Mapping[str, object]) -> Interval:
    """Return the interval described by ``record``'s ``start`` and ``end``.

    Raises :class:`ValueError` when ``record`` is not a mapping, lacks a
    bound, holds a malformed or non-UTC timestamp, or is empty or reversed.
    """
    if not isinstance(record, Mapping):
        raise ValueError(f"interval record must be a mapping, got {record!r}")
    for field in ("start", "end"):
        if field not in record:
            raise ValueError(f"interval record has no {field}: {dict(record)!r}")
    return Interval(_parse_bound(record["start"], "start"), _parse_bound(record["end"], "end"))


def parse_intervals(records: Iterable[Mapping[str, object]]) -> list[Interval]:
    """Return the intervals of ``records`` in input order; see :func:`parse_interval`."""
    return [parse_interval(record) for record in records]


def _sorted(intervals: Iterable[Interval]) -> list[Interval]:
    items = list(intervals)
    for item in items:
        if not isinstance(item, Interval):
            raise TypeError(f"expected Interval, got {item!r}")
    return sorted(items)


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union of ``intervals``, merging overlapping and touching ones."""
    merged: list[Interval] = []
    for item in _sorted(intervals):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def intersect_intervals(first: Iterable[Interval], second: Iterable[Interval]) -> list[Interval]:
    """Return the instants covered by both ``first`` and ``second``."""
    left, right = merge_intervals(first), merge_intervals(second)
    result: list[Interval] = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i].start, right[j].start)
        end = min(left[i].end, right[j].end)
        if start < end:
            result.append(Interval(start, end))
        if left[i].end <= right[j].end:
            i += 1
        else:
            j += 1
    return result


def subtract_intervals(first: Iterable[Interval], second: Iterable[Interval]) -> list[Interval]:
    """Return the instants covered by ``first`` but not by ``second``."""
    removals = merge_intervals(second)
    result: list[Interval] = []
    j = 0
    for item in merge_intervals(first):
        start = item.start
        while j < len(removals) and removals[j].end <= start:
            j += 1
        k = j
        while k < len(removals) and removals[k].start < item.end:
            if removals[k].start > start:
                result.append(Interval(start, removals[k].start))
            start = max(start, removals[k].end)
            k += 1
        if start < item.end:
            result.append(Interval(start, item.end))
    return result


def find_gaps(intervals: Iterable[Interval], *, window: Interval | None = None) -> list[Interval]:
    """Return the uncovered stretches of ``intervals``.

    Without ``window`` the gaps lie between the earliest start and the latest
    end; with it, they are the parts of ``window`` that ``intervals`` miss.
    """
    merged = merge_intervals(intervals)
    if window is not None:
        if not isinstance(window, Interval):
            raise TypeError(f"window must be an Interval, got {window!r}")
        return subtract_intervals([window], merged)
    return [Interval(before.end, after.start) for before, after in zip(merged, merged[1:])]


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the time covered by ``intervals``, counting overlaps once."""
    return sum((item.duration for item in merge_intervals(intervals)), timedelta(0))


def summarize_intervals(
    intervals: Iterable[Interval], *, window: Interval | None = None
) -> IntervalReport:
    """Return the union of ``intervals`` with its gaps and duration totals.

    With ``window`` the inputs are clipped to it first and the gaps cover the
    whole window, so ``covered + uncovered == window.duration``.
    """
    merged = merge_intervals(intervals)
    if window is not None:
        merged = intersect_intervals(merged, [window])
    gaps = find_gaps(merged, window=window)
    return IntervalReport(
        merged=merged,
        gaps=gaps,
        covered=total_duration(merged),
        uncovered=total_duration(gaps),
    )
