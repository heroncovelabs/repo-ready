"""Merge, intersect, and subtract half-open UTC timestamp intervals (variant d28f-169).

Intervals are half-open ``[start, end)``: an interval contains ``start`` but not
``end``, so ``[a, b)`` and ``[b, c)`` touch without overlapping and merge into
``[a, c)``. All timestamps must be timezone-aware; they are normalised to UTC.
Results are always sorted by ``(start, end)`` so output is deterministic
regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

__all__ = [
    "Interval",
    "IntervalError",
    "MergeResult",
    "coerce_interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]


class IntervalError(ValueError):
    """Raised when an interval or interval record is malformed."""


def _to_utc(value: Any, field: str) -> datetime:
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            value = datetime.fromisoformat(text)
        except ValueError as exc:
            raise IntervalError(f"{field}: invalid ISO 8601 timestamp {value!r}") from exc
    if not isinstance(value, datetime):
        raise IntervalError(f"{field}: expected datetime or ISO 8601 string, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise IntervalError(f"{field}: timestamp must be timezone-aware")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise IntervalError(f"start must be before end: {start.isoformat()} >= {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    def overlaps(self, other: Interval) -> bool:
        return self.start < other.end and other.start < self.end

    def contains(self, moment: datetime) -> bool:
        instant = _to_utc(moment, "moment")
        return self.start <= instant < self.end


@dataclass(frozen=True)
class MergeResult:
    """Union of a set of intervals with the gaps between merged runs."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta

    @property
    def span(self) -> Interval | None:
        """Smallest interval covering every merged run, or ``None`` if empty."""
        if not self.merged:
            return None
        return Interval(self.merged[0].start, self.merged[-1].end)

    @property
    def gap_total(self) -> timedelta:
        return sum((gap.duration for gap in self.gaps), timedelta())


def coerce_interval(record: Any) -> Interval:
    """Build an :class:`Interval` from an Interval, a ``(start, end)`` pair, or a mapping."""
    if isinstance(record, Interval):
        return record
    if isinstance(record, Mapping):
        missing = [key for key in ("start", "end") if key not in record]
        if missing:
            raise IntervalError(f"record missing key(s): {', '.join(missing)}")
        return Interval(record["start"], record["end"])
    if isinstance(record, (tuple, list)):
        if len(record) != 2:
            raise IntervalError(f"interval pair must have 2 items, got {len(record)}")
        return Interval(record[0], record[1])
    raise IntervalError(f"unsupported interval record type: {type(record).__name__}")


def _normalise(intervals: Iterable[Any]) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)) or not isinstance(intervals, Iterable):
        raise IntervalError("intervals must be an iterable of interval records")
    result = []
    for index, record in enumerate(intervals):
        try:
            result.append(coerce_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"interval[{index}]: {exc}") from exc
    return result


def _union(intervals: Iterable[Any]) -> tuple[Interval, ...]:
    merged: list[Interval] = []
    for interval in sorted(_normalise(intervals)):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return tuple(merged)


def _gaps(merged: tuple[Interval, ...]) -> tuple[Interval, ...]:
    return tuple(Interval(left.end, right.start) for left, right in zip(merged, merged[1:]))


def merge_intervals(intervals: Iterable[Any]) -> MergeResult:
    """Merge overlapping or touching intervals and report the gaps between them."""
    merged = _union(intervals)
    return MergeResult(
        merged=merged,
        gaps=_gaps(merged),
        total=sum((interval.duration for interval in merged), timedelta()),
    )


def find_gaps(intervals: Iterable[Any]) -> tuple[Interval, ...]:
    """Return the uncovered intervals between the merged runs of ``intervals``."""
    return _gaps(_union(intervals))


def total_duration(intervals: Iterable[Any]) -> timedelta:
    """Return the duration covered by ``intervals``, counting overlaps once."""
    return merge_intervals(intervals).total


def intersect_intervals(left: Iterable[Any], right: Iterable[Any]) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right`` as merged intervals."""
    a, b = _union(left), _union(right)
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


def subtract_intervals(base: Iterable[Any], removed: Iterable[Any]) -> tuple[Interval, ...]:
    """Return the time covered by ``base`` but not by ``removed`` as merged intervals."""
    cuts = _union(removed)
    result: list[Interval] = []
    for interval in _union(base):
        cursor = interval.start
        for cut in cuts:
            if cut.end <= cursor:
                continue
            if cut.start >= interval.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= interval.end:
                break
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return tuple(result)
