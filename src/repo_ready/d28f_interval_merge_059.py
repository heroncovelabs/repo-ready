"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d28f-059).

Pure standard library.  An :class:`Interval` covers ``[start, end)``: it
contains ``start`` but not ``end``, so ``[09:00, 10:00)`` and
``[10:00, 11:00)`` touch without overlapping and merge into one interval.

Both bounds must be timezone-aware datetimes with a zero UTC offset and
``start`` must be strictly before ``end``; bounds are normalised to
:data:`datetime.timezone.utc`.  :func:`parse_interval` builds an interval
from a mapping with ``start`` and ``end`` keys holding such datetimes or ISO
8601 strings with an explicit UTC offset (``Z`` or ``+00:00``).

Every function returning intervals returns them merged, sorted by start and
non-overlapping, so the output is deterministic regardless of input order.
Invalid input raises :class:`IntervalError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "IntervalSummary",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "parse_intervals",
    "subtract_intervals",
    "summarize_intervals",
    "total_duration",
]

_ZERO = timedelta(0)


class IntervalError(ValueError):
    """Raised when an interval or interval record is invalid."""


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{field} must be timezone-aware")
    if offset != _ZERO:
        raise IntervalError(f"{field} must be in UTC, got offset {offset}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open interval ``[start, end)`` in UTC."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise IntervalError(
                f"start must be before end, got {start.isoformat()} >= {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class IntervalSummary:
    """Merged coverage of a set of intervals with its internal gaps."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta


def _parse_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            raise IntervalError(f"{field} is not an ISO 8601 timestamp: {value!r}") from None
    return _require_utc(value, field)


def parse_interval(record: Mapping[str, object]) -> Interval:
    """Build an :class:`Interval` from a mapping with ``start`` and ``end``."""
    if not isinstance(record, Mapping):
        raise IntervalError(f"record must be a mapping, got {type(record).__name__}")
    missing = [key for key in ("start", "end") if key not in record]
    if missing:
        raise IntervalError(f"record is missing {', '.join(missing)}")
    return Interval(
        _parse_timestamp(record["start"], "start"),
        _parse_timestamp(record["end"], "end"),
    )


def parse_intervals(records: Iterable[Mapping[str, object]]) -> list[Interval]:
    """Parse every record; the error names the index of the first bad one."""
    intervals = []
    for index, record in enumerate(records):
        try:
            intervals.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"record {index}: {exc}") from None
    return intervals


def _checked(intervals: Iterable[Interval]) -> list[Interval]:
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(
                f"item {index} must be an Interval, got {type(item).__name__}"
            )
    return items


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Union overlapping and touching intervals, sorted by start."""
    merged: list[Interval] = []
    for item in sorted(_checked(intervals)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> list[Interval]:
    """Return the instants covered by both ``left`` and ``right``."""
    a, b = merge_intervals(left), merge_intervals(right)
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
    base: Iterable[Interval], removed: Iterable[Interval]
) -> list[Interval]:
    """Return the instants covered by ``base`` but not by ``removed``."""
    cuts = merge_intervals(removed)
    result: list[Interval] = []
    for item in merge_intervals(base):
        cursor = item.start
        for cut in cuts:
            if cut.end <= cursor:
                continue
            if cut.start >= item.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= item.end:
                break
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return result


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> list[Interval]:
    """Return the uncovered stretches between intervals.

    Without ``window`` only gaps between the first start and the last end are
    reported; with ``window`` every uncovered part of the window is reported.
    """
    merged = merge_intervals(intervals)
    if window is None:
        return [
            Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])
        ]
    if not isinstance(window, Interval):
        raise IntervalError(f"window must be an Interval, got {type(window).__name__}")
    return subtract_intervals([window], merged)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the length of the union, counting overlaps once."""
    return sum((item.duration for item in merge_intervals(intervals)), _ZERO)


def summarize_intervals(intervals: Iterable[Interval]) -> IntervalSummary:
    """Merge ``intervals`` and report their gaps and duration totals."""
    merged = merge_intervals(intervals)
    gaps = find_gaps(merged)
    return IntervalSummary(
        merged=tuple(merged),
        gaps=tuple(gaps),
        covered=total_duration(merged),
        uncovered=total_duration(gaps),
    )
