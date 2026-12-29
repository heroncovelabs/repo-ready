"""Merge, intersect and subtract half-open UTC time intervals (variant d29a-059).

Pure standard library.  An :class:`Interval` covers the half-open span
``[start, end)``: ``start`` is included and ``end`` is excluded, so
``[0, 1)`` and ``[1, 2)`` touch but do not overlap.

Every timestamp must be a :class:`datetime.datetime` with timezone information.
Aware values are converted to UTC; naive values are rejected because their
meaning is ambiguous.  Intervals must be non-empty (``start < end``).

Public API:

- :func:`merge_intervals`: sorted, disjoint, non-touching union.
- :func:`intersect_intervals`: overlap of two interval collections.
- :func:`subtract_intervals`: part of the first collection not covered by the second.
- :func:`find_gaps`: uncovered spans inside a window (or between the outermost intervals).
- :func:`total_duration`: total covered time, counting overlaps once.
- :func:`merge_report`: merged intervals, gaps and total duration in one call.

Results are always tuples sorted by ``start``, so output is deterministic.
Invalid arguments raise :class:`TypeError` (wrong type) or :class:`ValueError`
(wrong value).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "MergeReport",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "merge_report",
    "subtract_intervals",
    "total_duration",
]

_UTC = timezone.utc


def _to_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, not {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{field} must be timezone-aware (naive datetimes are ambiguous)")
    try:
        return value.astimezone(_UTC)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} is out of the representable UTC range") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``.

    Aware ``start``/``end`` values are normalised to UTC.  Raises
    :class:`TypeError` for non-datetime values and :class:`ValueError` for
    naive values, out-of-range values, or ``start >= end``.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise ValueError("interval start must be strictly before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


@dataclass(frozen=True)
class MergeReport:
    """Result of :func:`merge_report`.

    ``merged`` holds the covered spans (clipped to the window when one was
    given), ``gaps`` the uncovered spans inside the report range, and
    ``total`` the summed length of ``merged``.
    """

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta


def _coerce_intervals(intervals: object, field: str) -> tuple[Interval, ...]:
    if isinstance(intervals, (str, bytes, bytearray, Interval)):
        raise TypeError(f"{field} must be an iterable of Interval objects")
    try:
        items = tuple(intervals)  # type: ignore[call-overload]
    except TypeError as exc:
        raise TypeError(f"{field} must be an iterable of Interval objects") from exc
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{field}[{index}] must be an Interval, not {type(item).__name__}"
            )
    return items


def _coerce_window(window: object) -> Interval | None:
    if window is None:
        return None
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval or None, not {type(window).__name__}")
    return window


def _merge(items: tuple[Interval, ...]) -> list[Interval]:
    ordered = sorted(items, key=lambda iv: (iv.start, iv.end))
    merged: list[Interval] = []
    for iv in ordered:
        if merged and iv.start <= merged[-1].end:
            if iv.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, iv.end)
        else:
            merged.append(iv)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching spans."""
    return tuple(_merge(_coerce_intervals(intervals, "intervals")))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by both collections, as merged spans."""
    a = _merge(_coerce_intervals(first, "first"))
    b = _merge(_coerce_intervals(second, "second"))
    result: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i].start, b[j].start)
        hi = min(a[i].end, b[j].end)
        if lo < hi:
            result.append(Interval(lo, hi))
        if a[i].end <= b[j].end:
            i += 1
        else:
            j += 1
    return tuple(result)


def subtract_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by ``first`` but not by ``second``."""
    a = _merge(_coerce_intervals(first, "first"))
    b = _merge(_coerce_intervals(second, "second"))
    result: list[Interval] = []
    j = 0
    for iv in a:
        cursor = iv.start
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < iv.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            if cursor >= iv.end:
                break
            k += 1
        if cursor < iv.end:
            result.append(Interval(cursor, iv.end))
    return tuple(result)


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> tuple[Interval, ...]:
    """Return uncovered spans.

    With ``window``, the gaps are the parts of the window not covered by
    ``intervals``.  Without it, the gaps lie between the earliest start and
    latest end of ``intervals``.  No intervals and no window gives ``()``.
    """
    items = _coerce_intervals(intervals, "intervals")
    bound = _coerce_window(window)
    if bound is None:
        if not items:
            return ()
        bound = Interval(min(iv.start for iv in items), max(iv.end for iv in items))
    return subtract_intervals((bound,), items)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the covered time of ``intervals``, counting overlaps once."""
    merged = _merge(_coerce_intervals(intervals, "intervals"))
    return sum((iv.duration for iv in merged), timedelta(0))


def merge_report(
    intervals: Iterable[Interval], window: Interval | None = None
) -> MergeReport:
    """Merge ``intervals`` and report gaps and total duration.

    With ``window``, coverage is clipped to the window and ``gaps`` are the
    uncovered parts of the window.  Without it, the report covers the full
    extent of the intervals.
    """
    items = _coerce_intervals(intervals, "intervals")
    bound = _coerce_window(window)
    merged = _merge(items)
    if bound is not None:
        merged = list(intersect_intervals(merged, (bound,)))
    gaps = find_gaps(merged, bound)
    total = sum((iv.duration for iv in merged), timedelta(0))
    return MergeReport(merged=tuple(merged), gaps=gaps, total=total)
