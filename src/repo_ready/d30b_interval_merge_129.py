"""Half-open UTC timestamp interval utilities (variant d30b-129).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[a, b)`` and ``[b, c)`` touch but do not overlap.  Both
endpoints must be timezone-aware datetimes at UTC offset zero, and ``start``
must be strictly earlier than ``end``; anything else raises at construction.

Functions return lists sorted by ``(start, end)`` with no overlapping or
touching members, so results are deterministic for any input order.

- :func:`merge_intervals` - union of the inputs as disjoint intervals.
- :func:`intersect_intervals` - overlap of two interval collections.
- :func:`subtract_intervals` - part of the first collection not covered by the second.
- :func:`find_gaps` - uncovered parts of a window.
- :func:`total_duration` - summed length of the union.

Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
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


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open ``[start, end)`` span of UTC time.

    Raises ``TypeError`` when an endpoint is not a ``datetime``, and
    ``ValueError`` when an endpoint is naive or not at UTC offset zero, or when
    ``start`` is not strictly before ``end``.  Aware endpoints are stored with
    ``tzinfo=timezone.utc``.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = getattr(self, name)
            if not isinstance(value, datetime):
                raise TypeError(f"Interval.{name} must be a datetime, not {type(value).__name__}")
            offset = value.utcoffset()
            if offset is None:
                raise ValueError(f"Interval.{name} must be timezone-aware")
            if offset != timedelta(0):
                raise ValueError(f"Interval.{name} must be at UTC offset zero")
            object.__setattr__(self, name, value.astimezone(timezone.utc))
        if not self.start < self.end:
            raise ValueError("Interval.start must be strictly before Interval.end")

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


def _as_interval_list(intervals: object, name: str) -> list[Interval]:
    """Validate that ``intervals`` is a non-mapping, non-text iterable of Interval."""
    if isinstance(intervals, (str, bytes, bytearray, Mapping)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval, not {type(intervals).__name__}")
    items: list[Interval] = []
    for index, item in enumerate(intervals):
        if not isinstance(item, Interval):
            raise TypeError(f"{name}[{index}] must be an Interval, not {type(item).__name__}")
        items.append(item)
    return items


def _check_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, not {type(value).__name__}")
    return value


def _normalize(intervals: Iterable[Interval]) -> list[Interval]:
    """Sort and coalesce overlapping or touching intervals."""
    merged: list[Interval] = []
    for current in sorted(intervals, key=lambda iv: (iv.start, iv.end)):
        if merged and current.start <= merged[-1].end:
            if current.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, current.end)
        else:
            merged.append(current)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals.

    An empty input gives an empty list.  Intervals that touch (``a.end == b.start``)
    are coalesced into one.
    """
    return _normalize(_as_interval_list(intervals, "intervals"))


def intersect_intervals(first: Iterable[Interval], second: Iterable[Interval]) -> list[Interval]:
    """Return the times covered by both collections, as merged intervals."""
    left = merge_intervals(first)
    right = merge_intervals(second)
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
    """Return the times covered by ``first`` but not by ``second``, as merged intervals."""
    remaining = merge_intervals(first)
    cuts = merge_intervals(second)
    result: list[Interval] = []
    j = 0
    for span in remaining:
        cursor = span.start
        # Skip cuts that end before this span begins; they cannot affect later spans either.
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < span.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < span.end:
            result.append(Interval(cursor, span.end))
    return result


def find_gaps(intervals: Iterable[Interval], window: Interval) -> list[Interval]:
    """Return the parts of ``window`` not covered by ``intervals``, in order."""
    _check_interval(window, "window")
    return subtract_intervals([window], intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total length of the union of ``intervals`` (zero when empty)."""
    total = timedelta(0)
    for span in merge_intervals(intervals):
        total += span.duration
    return total
