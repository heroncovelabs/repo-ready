"""Merge, intersect, and subtract half-open UTC timestamp intervals (variant d28f-109).

Every interval is half-open, ``[start, end)``: it contains ``start`` but not
``end``. Two intervals that merely touch (``a.end == b.start``) therefore do not
overlap, have an empty intersection, and merge without leaving a gap.

All timestamps must be timezone-aware with a zero UTC offset; they are
normalised to :data:`datetime.timezone.utc`. Results are always merged,
non-overlapping, and sorted by start time, so output is deterministic
regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Union

__all__ = [
    "Interval",
    "IntervalError",
    "IntervalRecord",
    "MergeReport",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "subtract_intervals",
    "summarize_intervals",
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
        raise IntervalError(f"{field} must have a zero UTC offset, got {offset}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise IntervalError(f"start must be before end, got {start.isoformat()} >= {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


IntervalRecord = Union[Interval, Mapping[str, object], tuple[object, object], list[object]]


@dataclass(frozen=True)
class MergeReport:
    """Union of a set of intervals together with the gaps between them."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total_duration: timedelta
    gap_duration: timedelta
    span: Interval | None


def _parse_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise IntervalError(f"{field} is not an ISO-8601 timestamp: {value!r}") from exc
    return _require_utc(value, field)


def parse_interval(record: IntervalRecord) -> Interval:
    """Build an :class:`Interval` from an interval, a ``(start, end)`` pair, or a mapping.

    Mappings must have exactly the keys ``"start"`` and ``"end"``. Timestamps may be
    UTC datetimes or ISO-8601 strings with a UTC offset (``Z`` or ``+00:00``).
    """
    if isinstance(record, Interval):
        return record
    if isinstance(record, Mapping):
        keys = set(record)
        if keys != {"start", "end"}:
            raise IntervalError(f"record must have exactly the keys 'start' and 'end', got {sorted(map(str, keys))}")
        start, end = record["start"], record["end"]
    elif isinstance(record, (tuple, list)):
        if len(record) != 2:
            raise IntervalError(f"record must be a (start, end) pair, got {len(record)} items")
        start, end = record
    else:
        raise IntervalError(f"unsupported record type {type(record).__name__}")
    return Interval(_parse_timestamp(start, "start"), _parse_timestamp(end, "end"))


def _parse_all(records: Iterable[IntervalRecord]) -> list[Interval]:
    if isinstance(records, (str, bytes, Mapping, Interval)):
        raise IntervalError(f"expected an iterable of interval records, got {type(records).__name__}")
    parsed: list[Interval] = []
    for index, record in enumerate(records):
        try:
            parsed.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"record {index}: {exc}") from None
    return parsed


def merge_intervals(records: Iterable[IntervalRecord]) -> tuple[Interval, ...]:
    """Return the union of ``records`` as sorted, non-overlapping intervals.

    Overlapping and touching intervals are coalesced into one.
    """
    merged: list[Interval] = []
    for interval in sorted(_parse_all(records)):
        if merged and interval.start <= merged[-1].end:
            last = merged[-1]
            if interval.end > last.end:
                merged[-1] = Interval(last.start, interval.end)
        else:
            merged.append(interval)
    return tuple(merged)


def _gaps_between(merged: tuple[Interval, ...]) -> tuple[Interval, ...]:
    return tuple(Interval(left.end, right.start) for left, right in zip(merged, merged[1:]))


def find_gaps(records: Iterable[IntervalRecord]) -> tuple[Interval, ...]:
    """Return the uncovered intervals strictly between the merged ``records``."""
    return _gaps_between(merge_intervals(records))


def total_duration(records: Iterable[IntervalRecord]) -> timedelta:
    """Return the total time covered by ``records``, counting overlaps once."""
    return sum((interval.duration for interval in merge_intervals(records)), _ZERO)


def intersect_intervals(
    left: Iterable[IntervalRecord], right: Iterable[IntervalRecord]
) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``."""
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
    return tuple(result)


def subtract_intervals(
    base: Iterable[IntervalRecord], removed: Iterable[IntervalRecord]
) -> tuple[Interval, ...]:
    """Return the time covered by ``base`` but not by ``removed``."""
    cuts = merge_intervals(removed)
    result: list[Interval] = []
    j = 0
    for interval in merge_intervals(base):
        cursor = interval.start
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < interval.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return tuple(result)


def summarize_intervals(records: Iterable[IntervalRecord]) -> MergeReport:
    """Merge ``records`` and report the gaps, covered time, and overall span."""
    merged = merge_intervals(records)
    gaps = _gaps_between(merged)
    return MergeReport(
        merged=merged,
        gaps=gaps,
        total_duration=sum((interval.duration for interval in merged), _ZERO),
        gap_duration=sum((gap.duration for gap in gaps), _ZERO),
        span=Interval(merged[0].start, merged[-1].end) if merged else None,
    )
