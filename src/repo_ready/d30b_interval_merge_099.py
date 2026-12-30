"""Half-open UTC timestamp interval utilities (variant d30b-099).

An interval ``[start, end)`` includes ``start`` and excludes ``end``. All
timestamps are timezone-aware ``datetime`` objects; they are normalised to UTC
on construction. Naive datetimes are rejected. Only the standard library is
used.

Public API:

* :class:`Interval` - validated, normalised, immutable interval.
* :func:`merge_intervals` - sorted, coalesced, non-overlapping intervals.
* :func:`intersect_intervals` - overlap of two interval collections.
* :func:`subtract_intervals` - parts of one collection not covered by another.
* :func:`find_gaps` - uncovered spans between intervals (optionally in a window).
* :func:`total_duration` - summed length of the merged coverage.

Error policy: a value of the wrong type raises ``TypeError``; a value of the
right type but invalid content (naive or out-of-range datetime, empty or
reversed interval) raises ``ValueError``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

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
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is out of the representable UTC range") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if not start < end:
            raise ValueError("interval must satisfy start < end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    def contains(self, moment: datetime) -> bool:
        """Return True if ``moment`` lies in ``[start, end)``."""
        value = _to_utc(moment, "moment")
        return self.start <= value < self.end


def _coerce(intervals: Iterable[Interval], name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval objects")
    result: list[Interval] = []
    for item in intervals:
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name} must contain only Interval objects, "
                f"not {type(item).__name__}"
            )
        result.append(item)
    return result


def _coerce_single(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, not {type(value).__name__}")
    return value


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the coverage of ``intervals`` as sorted, disjoint intervals.

    Overlapping and touching intervals (``a.end == b.start``) are coalesced.
    Empty input yields an empty list. The result is deterministic and does not
    depend on input order.
    """
    items = sorted(_coerce(intervals, "intervals"), key=lambda i: (i.start, i.end))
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
    """Return the sorted, disjoint intervals covered by both inputs."""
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
    return result


def subtract_intervals(
    base: Iterable[Interval], removed: Iterable[Interval]
) -> list[Interval]:
    """Return the parts of ``base`` not covered by ``removed``.

    Results are sorted and disjoint. Subtracting nothing returns the merged
    base; subtracting everything returns an empty list.
    """
    kept = merge_intervals(base)
    cuts = merge_intervals(removed)
    result: list[Interval] = []
    j = 0
    for interval in kept:
        cursor = interval.start
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < interval.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            if cursor >= interval.end:
                break
            k += 1
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return result


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> list[Interval]:
    """Return the uncovered spans between ``intervals``.

    Without ``window``, gaps are the spans strictly between consecutive merged
    intervals (leading and trailing time is not reported). With ``window``, the
    gaps are the parts of the window not covered by any interval; if
    ``intervals`` is empty the whole window is one gap.
    """
    merged = merge_intervals(intervals)
    if window is not None:
        return subtract_intervals([_coerce_single(window, "window")], merged)
    return [
        Interval(earlier.end, later.start)
        for earlier, later in zip(merged, merged[1:])
    ]


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total covered length, counting overlaps only once."""
    return sum((i.duration for i in merge_intervals(intervals)), timedelta())
