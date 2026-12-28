"""Merge, intersect, and subtract half-open UTC timestamp intervals (variant d28f-129).

Every interval is half-open, ``[start, end)``, with timezone-aware UTC
endpoints and ``start < end``. Results are always normalised: sorted by
start, non-overlapping, and with adjacent intervals coalesced, so output is
deterministic regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

__all__ = [
    "Interval",
    "IntervalError",
    "MergeReport",
    "gaps",
    "intersect",
    "merge",
    "parse_interval",
    "subtract",
    "summarize",
    "total_duration",
]

_ZERO = timedelta(0)


class IntervalError(ValueError):
    """Raised when an interval or interval record is malformed."""


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{field} must be timezone-aware UTC, got naive datetime")
    if offset != _ZERO:
        raise IntervalError(f"{field} must be in UTC, got offset {offset}")
    return value


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        _require_utc(self.start, "start")
        _require_utc(self.end, "end")
        if self.start >= self.end:
            raise IntervalError(
                f"start must be before end, got {self.start.isoformat()} >= {self.end.isoformat()}"
            )

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeReport:
    """Normalised union of intervals with the gaps between them."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta


def _parse_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            value = datetime.fromisoformat(text)
        except ValueError as exc:
            raise IntervalError(f"{field} is not an ISO-8601 timestamp: {value!r}") from exc
    return _require_utc(value, field)


def parse_interval(record: Mapping[str, Any]) -> Interval:
    """Build an interval from a ``{"start": ..., "end": ...}`` record.

    Values may be UTC datetimes or ISO-8601 strings with a ``Z`` or
    ``+00:00`` suffix. Unknown keys are rejected.
    """
    if not isinstance(record, Mapping):
        raise IntervalError(f"record must be a mapping, got {type(record).__name__}")
    missing = sorted({"start", "end"} - record.keys())
    if missing:
        raise IntervalError(f"record is missing keys: {', '.join(missing)}")
    extra = sorted(str(key) for key in record.keys() - {"start", "end"})
    if extra:
        raise IntervalError(f"record has unexpected keys: {', '.join(extra)}")
    return Interval(
        _parse_timestamp(record["start"], "start"),
        _parse_timestamp(record["end"], "end"),
    )


def _validated(intervals: Iterable[Interval]) -> list[Interval]:
    if isinstance(intervals, (str, bytes)) or not isinstance(intervals, Iterable):
        raise IntervalError("intervals must be an iterable of Interval")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(
                f"intervals[{index}] must be an Interval, got {type(item).__name__}"
            )
    return items


def merge(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the sorted union, coalescing overlapping and touching intervals."""
    merged: list[Interval] = []
    for current in sorted(_validated(intervals)):
        if merged and current.start <= merged[-1].end:
            last = merged[-1]
            if current.end > last.end:
                merged[-1] = Interval(last.start, current.end)
        else:
            merged.append(current)
    return tuple(merged)


def _holes(merged: tuple[Interval, ...]) -> tuple[Interval, ...]:
    return tuple(Interval(left.end, right.start) for left, right in zip(merged, merged[1:]))


def gaps(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the uncovered intervals strictly between the merged intervals."""
    return _holes(merge(intervals))


def intersect(left: Iterable[Interval], right: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``."""
    a, b = merge(left), merge(right)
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


def subtract(base: Iterable[Interval], removed: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the time covered by ``base`` but not by ``removed``."""
    cuts = merge(removed)
    result: list[Interval] = []
    for interval in merge(base):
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


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total time covered by the union, counting overlaps once."""
    return sum((interval.duration for interval in merge(intervals)), _ZERO)


def summarize(intervals: Iterable[Interval]) -> MergeReport:
    """Return the merged union, its gaps, and covered/uncovered totals."""
    merged = merge(intervals)
    holes = _holes(merged)
    return MergeReport(
        merged=merged,
        gaps=holes,
        covered=sum((interval.duration for interval in merged), _ZERO),
        uncovered=sum((hole.duration for hole in holes), _ZERO),
    )
