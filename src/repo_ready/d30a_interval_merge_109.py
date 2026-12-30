"""Merge, intersect, and subtract half-open UTC timestamp intervals (variant d30a-109).

Every interval is half-open, ``[start, end)``, with timezone-aware UTC
endpoints and ``start < end``. Results are always sorted, non-overlapping,
and non-adjacent, so the output is deterministic regardless of input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "MergeReport",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "parse_timestamp",
    "subtract_intervals",
    "summarize",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?(?:Z|\+00:00)",
    re.ASCII,
)


class IntervalError(ValueError):
    """Raised when an interval or timestamp is malformed."""


def _require_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{name} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{name} must be timezone-aware UTC")
    if offset != timedelta(0):
        raise IntervalError(f"{name} must be in UTC, got offset {offset}")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise IntervalError(f"start must be before end: {start.isoformat()} >= {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeReport:
    """Merged coverage of a set of intervals with the gaps between them."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta


def parse_timestamp(text: object) -> datetime:
    """Parse a strict ISO 8601 UTC timestamp such as ``2024-01-02T03:04:05Z``."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"malformed UTC timestamp: {text!r}")
    year, month, day, hour, minute, second, fraction = match.groups()
    micro = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second), micro, tzinfo=timezone.utc
        )
    except ValueError as exc:
        raise IntervalError(f"out-of-range UTC timestamp: {text!r}") from exc


def parse_interval(record: object) -> Interval:
    """Build an :class:`Interval` from a mapping with exactly ``start`` and ``end`` strings."""
    if not isinstance(record, Mapping):
        raise IntervalError(f"interval record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != {"start", "end"}:
        raise IntervalError(f"interval record must have exactly 'start' and 'end' keys, got {sorted(map(str, keys))}")
    return Interval(parse_timestamp(record["start"]), parse_timestamp(record["end"]))


def _validated(intervals: Iterable[Interval], name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping, Interval)) or not isinstance(intervals, Iterable):
        raise IntervalError(f"{name} must be an iterable of Interval")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(f"{name}[{index}] must be an Interval, got {type(item).__name__}")
    return items


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the sorted union, joining overlapping and touching intervals."""
    merged: list[Interval] = []
    for item in sorted(_validated(intervals, "intervals")):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def find_gaps(intervals: Iterable[Interval], window: Interval | None = None) -> list[Interval]:
    """Return the uncovered spans between intervals, optionally bounded by ``window``.

    Without a window, only gaps strictly between merged intervals are reported.
    With a window, the uncovered parts of the window are reported, including
    leading and trailing spans.
    """
    merged = merge_intervals(intervals)
    if window is not None:
        if not isinstance(window, Interval):
            raise IntervalError(f"window must be an Interval, got {type(window).__name__}")
        return subtract_intervals([window], merged)
    return [Interval(left.end, right.start) for left, right in zip(merged, merged[1:])]


def intersect_intervals(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Return the sorted spans covered by both ``left`` and ``right``."""
    a = merge_intervals(_validated(left, "left"))
    b = merge_intervals(_validated(right, "right"))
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


def subtract_intervals(base: Iterable[Interval], removed: Iterable[Interval]) -> list[Interval]:
    """Return the sorted spans of ``base`` not covered by ``removed``."""
    a = merge_intervals(_validated(base, "base"))
    b = merge_intervals(_validated(removed, "removed"))
    result: list[Interval] = []
    j = 0
    for item in a:
        cursor = item.start
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < item.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return result


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total covered time, counting overlaps once."""
    return sum((item.duration for item in merge_intervals(intervals)), timedelta(0))


def summarize(intervals: Iterable[Interval], window: Interval | None = None) -> MergeReport:
    """Merge ``intervals`` and report gaps and duration totals."""
    items = _validated(intervals, "intervals")
    merged = merge_intervals(items)
    gaps = find_gaps(merged, window)
    covered = merged if window is None else intersect_intervals(merged, [window])
    return MergeReport(
        merged=tuple(merged),
        gaps=tuple(gaps),
        covered=total_duration(covered),
        gap_total=total_duration(gaps),
    )
