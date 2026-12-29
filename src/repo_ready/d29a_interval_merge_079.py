"""Merge, intersect and subtract half-open UTC timestamp intervals (d29a-079).

Pure standard library.  An :class:`Interval` covers ``[start, end)``: ``start``
is included and ``end`` is excluded, so ``[a, b)`` and ``[b, c)`` touch and
merge into ``[a, c)``.

Both bounds must be :class:`datetime.datetime` objects with a timezone; they
are normalised to UTC.  Naive datetimes, non-datetime values and empty or
reversed intervals (``start >= end``) are rejected with :class:`TypeError` or
:class:`ValueError`.

Public API:

- :func:`merge_intervals`: sorted, non-overlapping, non-touching union.
- :func:`intersect_intervals`: the parts covered by both inputs.
- :func:`subtract_intervals`: the parts of ``base`` not covered by ``removed``.
- :func:`find_gaps`: uncovered stretches between intervals, optionally
  restricted to a window.
- :func:`total_duration`: total covered time of the union.
- :func:`report_gaps`: a :class:`GapReport` with gaps and duration totals.

Results are always tuples in ascending order, so output is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "GapReport",
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "report_gaps",
    "subtract_intervals",
    "total_duration",
]


def _to_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} cannot be converted to UTC: {exc}") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise ValueError("interval must satisfy start < end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class GapReport:
    """Uncovered gaps inside a window, plus covered and uncovered totals."""

    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta


def _as_intervals(values: object, name: str) -> tuple[Interval, ...]:
    if values is None or isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable of Interval")
    if not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval")
    items = tuple(values)
    for item in items:
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name} must contain Interval objects, got {type(item).__name__}"
            )
    return items


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals."""
    items = sorted(_as_intervals(intervals, "intervals"), key=lambda i: (i.start, i.end))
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
    """Return the time covered by both ``first`` and ``second``."""
    a = merge_intervals(first)
    b = merge_intervals(second)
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
    """Return the parts of ``base`` that are not covered by ``removed``."""
    cuts = merge_intervals(removed)
    result: list[Interval] = []
    for piece in merge_intervals(base):
        cursor = piece.start
        for cut in cuts:
            if cut.end <= cursor:
                continue
            if cut.start >= piece.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= piece.end:
                break
        if cursor < piece.end:
            result.append(Interval(cursor, piece.end))
    return tuple(result)


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> tuple[Interval, ...]:
    """Return uncovered stretches.

    Without ``window``, gaps lie between consecutive covered stretches.  With a
    ``window``, the gaps are the parts of the window not covered by
    ``intervals``, including leading and trailing uncovered time.
    """
    if window is not None and not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval or None, got {type(window).__name__}")
    covered = merge_intervals(intervals)
    if window is not None:
        return subtract_intervals((window,), covered)
    return tuple(
        Interval(prev.end, nxt.start) for prev, nxt in zip(covered, covered[1:])
    )


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total covered time; overlapping time is counted once."""
    return sum((i.duration for i in merge_intervals(intervals)), timedelta())


def report_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> GapReport:
    """Return the gaps and duration totals for ``intervals`` within ``window``.

    With a window, ``covered + uncovered`` equals the window length exactly.
    Without one, ``uncovered`` is the total time between covered stretches.
    """
    items = _as_intervals(intervals, "intervals")
    if window is not None and not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval or None, got {type(window).__name__}")
    gaps = find_gaps(items, window)
    if window is not None:
        covered = total_duration(intersect_intervals(items, (window,)))
    else:
        covered = total_duration(items)
    uncovered = sum((g.duration for g in gaps), timedelta())
    return GapReport(gaps=gaps, covered=covered, uncovered=uncovered)
