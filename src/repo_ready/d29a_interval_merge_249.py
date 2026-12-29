"""Half-open UTC timestamp interval utilities (variant d29a-249).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and
``end`` is excluded, so two intervals that share only an endpoint do not
overlap, while ``[a, b)`` followed by ``[b, c)`` is contiguous and merges into
``[a, c)``.

Both endpoints must be timezone-aware :class:`datetime.datetime` values; they
are normalized to UTC on construction. Naive datetimes are rejected rather than
guessed at. Intervals must be non-empty (``start < end``).

All public functions return fresh lists sorted by ``(start, end)``, so the
output for a given input is deterministic. Only the standard library is used.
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


def _normalize_timestamp(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError(f"{name} cannot be represented in UTC") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _normalize_timestamp(self.start, "start")
        end = _normalize_timestamp(self.end, "end")
        if not start < end:
            raise ValueError("interval start must be strictly before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


def _coerce_intervals(intervals: object, name: str) -> list[Interval]:
    try:
        iterator = iter(intervals)  # type: ignore[call-overload]
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of Interval") from exc
    result: list[Interval] = []
    for index, item in enumerate(iterator):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, not {type(item).__name__}"
            )
        result.append(item)
    return result


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union as sorted, disjoint, non-adjacent intervals.

    Overlapping and touching intervals (``a.end == b.start``) are combined.
    An empty input yields an empty list.
    """
    items = sorted(_coerce_intervals(intervals, "intervals"))
    merged: list[Interval] = []
    for item in items:
        if merged and item.start <= merged[-1].end:
            last = merged[-1]
            if item.end > last.end:
                merged[-1] = Interval(last.start, item.end)
        else:
            merged.append(item)
    return merged


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> list[Interval]:
    """Return the set of instants covered by both ``left`` and ``right``."""
    a = merge_intervals(left)
    b = merge_intervals(right)
    result: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i].start, b[j].start)
        hi = min(a[i].end, b[j].end)
        if lo < hi:
            result.append(Interval(lo, hi))
        if a[i].end < b[j].end:
            i += 1
        else:
            j += 1
    return result


def subtract_intervals(
    base: Iterable[Interval], removals: Iterable[Interval]
) -> list[Interval]:
    """Return the instants covered by ``base`` but not by ``removals``."""
    minuend = merge_intervals(base)
    cut = merge_intervals(removals)
    result: list[Interval] = []
    j = 0
    for piece in minuend:
        while j < len(cut) and cut[j].end <= piece.start:
            j += 1
        cursor = piece.start
        k = j
        while k < len(cut) and cut[k].start < piece.end:
            if cut[k].start > cursor:
                result.append(Interval(cursor, cut[k].start))
            cursor = max(cursor, cut[k].end)
            k += 1
        if cursor < piece.end:
            result.append(Interval(cursor, piece.end))
    return result


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> list[Interval]:
    """Report the uncovered time.

    Without ``window``, returns the gaps strictly between the merged intervals
    (time before the first and after the last interval is not a gap). With a
    ``window``, returns every part of the window that no interval covers.
    """
    if window is not None and not isinstance(window, Interval):
        raise TypeError(
            f"window must be an Interval or None, not {type(window).__name__}"
        )
    covered = merge_intervals(intervals)
    if window is not None:
        return subtract_intervals([window], covered)
    return [
        Interval(prev.end, nxt.start) for prev, nxt in zip(covered, covered[1:])
    ]


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total covered time, counting overlapping time once."""
    return sum(
        (item.duration for item in merge_intervals(intervals)), timedelta(0)
    )
