"""Merge, intersect and subtract half-open UTC timestamp intervals (d30b-079).

Pure standard library.  An :class:`Interval` covers the half-open span
``[start, end)``: ``start`` is included, ``end`` is excluded, so two intervals
that only touch (``a.end == b.start``) do not overlap but *are* adjacent and
therefore merge.

Endpoints may be timezone-aware :class:`datetime.datetime` objects or ISO 8601
strings carrying an explicit offset (``"Z"`` included).  They are normalised
to aware UTC datetimes.  Naive datetimes, date-only strings and unparsable
strings are rejected with :class:`ValueError`; values of the wrong type are
rejected with :class:`TypeError`.

Public API:

- :class:`Interval`: validated, frozen ``[start, end)`` record.
- :func:`merge_intervals`: sorted, non-overlapping, non-adjacent result.
- :func:`intersect_intervals`: pieces covered by both inputs.
- :func:`subtract_intervals`: pieces of ``base`` not covered by ``remove``.
- :func:`find_gaps`: uncovered spans between the intervals, optionally clipped
  to a ``window``.
- :func:`total_duration`: total covered time, overlaps counted once.

All list results are sorted by ``(start, end)`` so output is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Union

__all__ = [
    "Interval",
    "IntervalLike",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]

TimestampLike = Union[datetime, str]
IntervalLike = Union["Interval", tuple, list]


def _to_utc(value: object, field: str) -> datetime:
    """Return ``value`` as an aware UTC datetime, validating its type."""
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field} is not an ISO 8601 timestamp: {value!r}") from exc
        value = parsed
    if not isinstance(value, datetime):
        raise TypeError(
            f"{field} must be a datetime or ISO 8601 string, "
            f"not {type(value).__name__}"
        )
    if value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware, got a naive datetime")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} is out of the representable UTC range") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``.

    Both endpoints are validated and normalised to aware UTC datetimes on
    construction.  Instances are immutable and hashable.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if not start < end:
            raise ValueError(
                f"interval must satisfy start < end, got start={start.isoformat()} "
                f"end={end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


def _coerce_interval(value: object) -> Interval:
    """Accept an :class:`Interval` or a ``(start, end)`` pair (tuple or list)."""
    if isinstance(value, Interval):
        return value
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(
                f"interval pair must have exactly 2 items, got {len(value)}"
            )
        return Interval(value[0], value[1])
    raise TypeError(
        "interval must be an Interval or a (start, end) pair, "
        f"not {type(value).__name__}"
    )


def _coerce_intervals(intervals: object, name: str) -> list[Interval]:
    """Validate a collection of intervals and return it as a list."""
    if isinstance(intervals, (str, bytes, bytearray, Mapping)) or not isinstance(
        intervals, Iterable
    ):
        raise TypeError(
            f"{name} must be an iterable of intervals, not {type(intervals).__name__}"
        )
    return [_coerce_interval(item) for item in intervals]


def _coerce_window(window: object) -> Interval | None:
    if window is None:
        return None
    return _coerce_interval(window)


def _sort_key(interval: Interval) -> tuple[datetime, datetime]:
    return (interval.start, interval.end)


def merge_intervals(intervals: Iterable[IntervalLike]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-adjacent spans.

    Empty input gives an empty list.  Overlapping and touching intervals
    (``a.end == b.start``) are combined.

    Raises:
        TypeError: ``intervals`` is not an iterable of intervals/pairs.
        ValueError: an item is malformed (naive, empty, reversed, bad string).
    """
    items = sorted(_coerce_intervals(intervals, "intervals"), key=_sort_key)
    merged: list[Interval] = []
    for item in items:
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def intersect_intervals(
    first: Iterable[IntervalLike], second: Iterable[IntervalLike]
) -> list[Interval]:
    """Return the time covered by both ``first`` and ``second``.

    Each side is merged first, so overlapping inputs are handled.  The result
    is sorted and disjoint.

    Raises:
        TypeError / ValueError: as for :func:`merge_intervals`.
    """
    left = merge_intervals(first)
    right = merge_intervals(second)
    result: list[Interval] = []
    i = j = 0
    while i < len(left) and j < len(right):
        lo = max(left[i].start, right[j].start)
        hi = min(left[i].end, right[j].end)
        if lo < hi:
            result.append(Interval(lo, hi))
        if left[i].end < right[j].end:
            i += 1
        else:
            j += 1
    return result


def subtract_intervals(
    base: Iterable[IntervalLike], remove: Iterable[IntervalLike]
) -> list[Interval]:
    """Return the parts of ``base`` not covered by ``remove``.

    Both sides are merged first.  The result is sorted and disjoint.

    Raises:
        TypeError / ValueError: as for :func:`merge_intervals`.
    """
    kept = merge_intervals(base)
    cut = merge_intervals(remove)
    result: list[Interval] = []
    j = 0
    for span in kept:
        cursor = span.start
        # Skip cuts that end before this span begins; they cannot affect later
        # spans either, because spans are sorted and disjoint.
        while j < len(cut) and cut[j].end <= span.start:
            j += 1
        k = j
        while k < len(cut) and cut[k].start < span.end:
            if cut[k].start > cursor:
                result.append(Interval(cursor, cut[k].start))
            if cut[k].end > cursor:
                cursor = cut[k].end
            k += 1
        if cursor < span.end:
            result.append(Interval(cursor, span.end))
    return result


def find_gaps(
    intervals: Iterable[IntervalLike], window: IntervalLike | None = None
) -> list[Interval]:
    """Return the uncovered spans between ``intervals``.

    Without ``window`` the gaps are the spans strictly between the first and
    last covered instants.  With ``window`` (an :class:`Interval` or pair), the
    gaps are everything inside the window that no interval covers, including
    leading and trailing time.

    Raises:
        TypeError: ``window`` is neither ``None`` nor an interval/pair, or
            ``intervals`` is not an iterable of intervals/pairs.
        ValueError: as for :func:`merge_intervals`.
    """
    clip = _coerce_window(window)
    covered = merge_intervals(intervals)
    if clip is not None:
        return subtract_intervals([clip], covered)
    gaps: list[Interval] = []
    for before, after in zip(covered, covered[1:]):
        gaps.append(Interval(before.end, after.start))
    return gaps


def total_duration(intervals: Iterable[IntervalLike]) -> timedelta:
    """Return the total time covered by ``intervals``, overlaps counted once.

    An empty input gives ``timedelta(0)``.

    Raises:
        TypeError / ValueError: as for :func:`merge_intervals`.
    """
    total = timedelta(0)
    for span in merge_intervals(intervals):
        total += span.duration
    return total
