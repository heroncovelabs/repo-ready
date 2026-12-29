"""Half-open UTC timestamp interval algebra (variant d29a-229).

An :class:`Interval` covers the half-open range ``[start, end)``.  Both bounds
must be timezone-aware ``datetime`` values; they are normalised to UTC.  Naive
datetimes, non-datetime values and empty or reversed intervals (``start >=
end``) are rejected.

Public operations:

* :func:`merge_intervals` - sorted, coalesced union (touching intervals join).
* :func:`intersect_intervals` - pairwise overlap of two interval collections.
* :func:`subtract_intervals` - parts of the first collection not covered by the
  second.
* :func:`find_gaps` - uncovered sub-ranges inside a bounding window.
* :func:`total_duration` - summed length of the merged union.

Results are always sorted by ``(start, end)`` and never contain empty or
overlapping intervals.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, List, Sequence, Tuple

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]


def _check_utc_datetime(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range when converted to UTC") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _check_utc_datetime(self.start, "start")
        end = _check_utc_datetime(self.end, "end")
        if start >= end:
            raise ValueError(
                f"interval must satisfy start < end, got {start.isoformat()} "
                f"and {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    def overlaps(self, other: "Interval") -> bool:
        """True when the two intervals share at least one instant."""
        _require_interval(other, "other")
        return self.start < other.end and other.start < self.end


def _require_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, got {type(value).__name__}")
    return value


def _as_intervals(intervals: Iterable[Interval], name: str) -> List[Interval]:
    if isinstance(intervals, (str, bytes, bytearray)) or not isinstance(
        intervals, Iterable
    ):
        raise TypeError(f"{name} must be an iterable of Interval objects")
    result: List[Interval] = []
    for index, item in enumerate(intervals):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, got {type(item).__name__}"
            )
        result.append(item)
    return result


def _coalesce(items: Sequence[Interval]) -> List[Interval]:
    """Merge already-validated intervals into a sorted disjoint list."""
    merged: List[Interval] = []
    for item in sorted(items, key=lambda iv: (iv.start, iv.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> List[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching parts.

    Touching intervals such as ``[a, b)`` and ``[b, c)`` are joined into
    ``[a, c)``.  An empty input yields an empty list.
    """
    return _coalesce(_as_intervals(intervals, "intervals"))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> List[Interval]:
    """Return the instants covered by both collections, as merged intervals."""
    a = merge_intervals(first)
    b = merge_intervals(second)
    out: List[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i].start, b[j].start)
        end = min(a[i].end, b[j].end)
        if start < end:
            out.append(Interval(start, end))
        if a[i].end <= b[j].end:
            i += 1
        else:
            j += 1
    return out


def subtract_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> List[Interval]:
    """Return the instants covered by ``first`` but not by ``second``."""
    a = merge_intervals(first)
    b = merge_intervals(second)
    out: List[Interval] = []
    for item in a:
        cursor = item.start
        for cut in b:
            if cut.end <= cursor:
                continue
            if cut.start >= item.end:
                break
            if cut.start > cursor:
                out.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= item.end:
                break
        if cursor < item.end:
            out.append(Interval(cursor, item.end))
    return out


def find_gaps(intervals: Iterable[Interval], window: Interval) -> List[Interval]:
    """Return the parts of ``window`` not covered by any of ``intervals``."""
    _require_interval(window, "window")
    return subtract_intervals([window], intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total length of the union of ``intervals`` (overlaps counted once)."""
    merged = merge_intervals(intervals)
    total = timedelta(0)
    for item in merged:
        total += item.duration
    return total
