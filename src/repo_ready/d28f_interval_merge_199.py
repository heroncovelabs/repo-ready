"""Merge, intersect, and subtract half-open UTC timestamp intervals.

An interval ``[start, end)`` contains ``start`` and excludes ``end``. Two
intervals that touch (``a.end == b.start``) are adjacent, not overlapping, and
``merge_intervals`` joins them. All timestamps are normalised to UTC.

Every public function accepts any iterable of :class:`Interval` objects and
returns a tuple sorted by start time. Non-``Interval`` items raise
``TypeError``; invalid timestamps or empty/reversed intervals raise
``ValueError``. The module uses only the standard library.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

UTC = timezone.utc


@dataclass(frozen=True)
class Interval:
    """A half-open ``[start, end)`` span of timezone-aware datetimes.

    Both bounds are converted to UTC. ``start`` must be strictly before
    ``end``, so empty and reversed intervals are rejected.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise ValueError(
                f"interval start must be before end, got {start.isoformat()} >= {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


def parse_timestamp(text: str) -> datetime:
    """Parse an ISO-8601 timestamp that carries a UTC offset or ``Z``.

    Raises ``TypeError`` for non-strings and ``ValueError`` for empty,
    malformed or timezone-naive values.
    """
    if not isinstance(text, str):
        raise TypeError(f"timestamp must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise ValueError("timestamp must not be empty")
    candidate = stripped[:-1] + "+00:00" if stripped.endswith(("Z", "z")) else stripped
    try:
        value = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise ValueError(f"invalid ISO-8601 timestamp {text!r}") from exc
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"timestamp {text!r} must include a UTC offset or 'Z'")
    return value.astimezone(UTC)


def parse_interval(start: str, end: str) -> Interval:
    """Build an :class:`Interval` from two ISO-8601 timestamp strings."""
    return Interval(parse_timestamp(start), parse_timestamp(end))


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the minimal sorted set of disjoint, non-adjacent intervals.

    Overlapping and touching intervals are combined. An empty input gives ``()``.
    """
    items = _checked(intervals)
    merged: list[Interval] = []
    for item in sorted(items, key=lambda iv: (iv.start, iv.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the times covered by both inputs, as merged intervals."""
    left = merge_intervals(first)
    right = merge_intervals(second)
    result: list[Interval] = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i].start, right[j].start)
        end = min(left[i].end, right[j].end)
        if start < end:
            result.append(Interval(start, end))
        if left[i].end < right[j].end:
            i += 1
        else:
            j += 1
    return tuple(result)


def subtract_intervals(
    minuend: Iterable[Interval], subtrahend: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the times in ``minuend`` that are not covered by ``subtrahend``."""
    base = merge_intervals(minuend)
    cut = merge_intervals(subtrahend)
    result: list[Interval] = []
    for span in base:
        cursor = span.start
        for hole in cut:
            if hole.end <= cursor:
                continue
            if hole.start >= span.end:
                break
            if hole.start > cursor:
                result.append(Interval(cursor, hole.start))
            cursor = max(cursor, hole.end)
            if cursor >= span.end:
                break
        if cursor < span.end:
            result.append(Interval(cursor, span.end))
    return tuple(result)


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> tuple[Interval, ...]:
    """Report the uncovered spans between the given intervals.

    Without ``window``, gaps are the spans strictly between consecutive merged
    intervals; leading and trailing time is not a gap. With ``window``, gaps are
    the parts of the window that no interval covers.
    """
    if window is not None:
        if not isinstance(window, Interval):
            raise TypeError(f"window must be an Interval, got {type(window).__name__}")
        return subtract_intervals((window,), intervals)
    merged = merge_intervals(intervals)
    return tuple(
        Interval(before.end, after.start) for before, after in zip(merged, merged[1:])
    )


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Total covered time, counting overlapping time only once."""
    return sum((iv.duration for iv in merge_intervals(intervals)), timedelta(0))


def _checked(intervals: Iterable[Interval]) -> list[Interval]:
    if isinstance(intervals, (str, bytes)) or not isinstance(intervals, Iterable):
        raise TypeError("intervals must be an iterable of Interval objects")
    items = list(intervals)
    for item in items:
        if not isinstance(item, Interval):
            raise TypeError(f"expected Interval, got {type(item).__name__}")
    return items


def _to_utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)
