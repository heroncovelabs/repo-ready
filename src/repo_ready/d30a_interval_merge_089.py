"""Half-open UTC interval utilities: merge, intersect, subtract, gaps, totals.

An :class:`Interval` is the half-open span ``[start, end)``.  Both bounds must
be timezone-aware :class:`datetime.datetime` values; they are normalised to
UTC on construction, so intervals written with different offsets compare equal
when they denote the same instants.  Naive datetimes, non-datetime values and
empty or reversed spans (``end <= start``) are rejected with an error.

Functions take any iterable of :class:`Interval` objects and never mutate their
inputs.  Results are always sorted by ``(start, end)`` and are canonical: the
returned intervals are pairwise disjoint and non-adjacent, so
``[a, b)`` followed by ``[b, c)`` is reported as the single span ``[a, c)``.

Only the standard library is used.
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


def _normalise_instant(name: str, value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} cannot be represented in UTC") from exc


@dataclass(frozen=True)
class Interval:
    """A half-open UTC span ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _normalise_instant("start", self.start)
        end = _normalise_instant("end", self.end)
        if end <= start:
            raise ValueError("end must be later than start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the span."""
        return self.end - self.start


def _require_interval(name: str, value: object) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must contain Interval objects, got {type(value).__name__}")
    return value


def _collect(name: str, intervals: object) -> list[Interval]:
    if isinstance(intervals, (str, bytes, bytearray)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval objects")
    return [_require_interval(name, item) for item in intervals]


def _canonical(intervals: list[Interval]) -> list[Interval]:
    """Sort and coalesce overlapping or touching intervals (inputs validated)."""
    ordered = sorted(intervals, key=lambda iv: (iv.start, iv.end))
    merged: list[Interval] = []
    for iv in ordered:
        if merged and iv.start <= merged[-1].end:
            if iv.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, iv.end)
        else:
            merged.append(iv)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-adjacent spans."""
    return _canonical(_collect("intervals", intervals))


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> list[Interval]:
    """Return the instants covered by both ``left`` and ``right``."""
    a = merge_intervals(left)
    b = merge_intervals(right)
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
    base: Iterable[Interval], removals: Iterable[Interval]
) -> list[Interval]:
    """Return the instants covered by ``base`` but not by ``removals``."""
    remaining = merge_intervals(base)
    cuts = merge_intervals(removals)
    result: list[Interval] = []
    j = 0
    for iv in remaining:
        cursor = iv.start
        # Skip cuts that end before this interval begins.
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < iv.end:
            cut = cuts[k]
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= iv.end:
                break
            k += 1
        if cursor < iv.end:
            result.append(Interval(cursor, iv.end))
    return result


def find_gaps(intervals: Iterable[Interval], window: Interval) -> list[Interval]:
    """Return the parts of ``window`` not covered by ``intervals``."""
    _require_interval("window", window)
    return subtract_intervals([window], intervals)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total covered time; overlapping time is counted once."""
    merged = merge_intervals(intervals)
    total = timedelta(0)
    for iv in merged:
        total += iv.duration
    return total
