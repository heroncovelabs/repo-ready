"""Merge, intersect, and subtract half-open UTC timestamp intervals (variant d28f-189).

Every interval is half-open, ``[start, end)``: it contains ``start`` but not
``end``. Intervals that merely touch (``a.end == b.start``) therefore share no
instant; merging coalesces them while intersection treats them as disjoint.

All timestamps must be timezone-aware and in UTC. Results are always sorted by
``(start, end)``, so output is deterministic regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "MergeReport",
    "find_gaps",
    "intersect_intervals",
    "interval_from_record",
    "merge_intervals",
    "subtract_intervals",
    "summarize",
    "total_duration",
]


class IntervalError(ValueError):
    """Raised when an interval or interval record is malformed."""


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{field} must be timezone-aware (UTC)")
    if offset != timedelta(0):
        raise IntervalError(f"{field} must be in UTC, got offset {offset}")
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
    """Union of a set of intervals with the gaps between its pieces."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total_duration: timedelta
    gap_duration: timedelta


def _parse_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise IntervalError(f"{field} is not an ISO 8601 timestamp: {value!r}") from exc
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be an ISO 8601 string or datetime, got {type(value).__name__}")
    return value


def interval_from_record(record: Mapping[str, object]) -> Interval:
    """Build an :class:`Interval` from a ``{"start": ..., "end": ...}`` record.

    Values may be ISO 8601 strings with an explicit UTC offset (``Z`` or
    ``+00:00``) or timezone-aware UTC datetimes. Extra keys are rejected.
    """
    if not isinstance(record, Mapping):
        raise IntervalError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != {"start", "end"}:
        missing = sorted({"start", "end"} - keys)
        extra = sorted(str(key) for key in keys - {"start", "end"})
        raise IntervalError(f"record must have exactly 'start' and 'end' keys (missing={missing}, extra={extra})")
    return Interval(
        _parse_timestamp(record["start"], "start"),
        _parse_timestamp(record["end"], "end"),
    )


def _validated(intervals: Iterable[Interval], name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)):
        raise TypeError(f"{name} must be an iterable of Interval, got {type(intervals).__name__}")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise TypeError(f"{name}[{index}] must be an Interval, got {type(item).__name__}")
    return items


def _merge(items: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for interval in sorted(items):
        if merged and interval.start <= merged[-1].end:
            last = merged[-1]
            if interval.end > last.end:
                merged[-1] = Interval(last.start, interval.end)
        else:
            merged.append(interval)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the sorted union of ``intervals``; overlapping or touching ones coalesce."""
    return _merge(_validated(intervals, "intervals"))


def find_gaps(intervals: Iterable[Interval], within: Interval | None = None) -> list[Interval]:
    """Return the uncovered stretches between ``intervals``.

    Without ``within`` only interior gaps are reported. With ``within`` the
    result is every part of that window not covered by ``intervals``,
    including any leading or trailing stretch.
    """
    items = _validated(intervals, "intervals")
    if within is not None:
        if not isinstance(within, Interval):
            raise TypeError(f"within must be an Interval, got {type(within).__name__}")
        return _subtract([within], items)
    merged = _merge(items)
    return [Interval(left.end, right.start) for left, right in zip(merged, merged[1:])]


def intersect_intervals(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Return the instants covered by both ``left`` and ``right``."""
    a = _merge(_validated(left, "left"))
    b = _merge(_validated(right, "right"))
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


def _subtract(base: list[Interval], removals: list[Interval]) -> list[Interval]:
    cuts = _merge(removals)
    result: list[Interval] = []
    for piece in _merge(base):
        cursor = piece.start
        for cut in cuts:
            if cut.end <= cursor:
                continue
            if cut.start >= piece.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= piece.end:
                break
        if cursor < piece.end:
            result.append(Interval(cursor, piece.end))
    return result


def subtract_intervals(base: Iterable[Interval], removals: Iterable[Interval]) -> list[Interval]:
    """Return the instants covered by ``base`` but not by ``removals``."""
    return _subtract(_validated(base, "base"), _validated(removals, "removals"))


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the length of the union of ``intervals``; overlaps count once."""
    return sum((interval.duration for interval in merge_intervals(intervals)), timedelta(0))


def summarize(intervals: Iterable[Interval]) -> MergeReport:
    """Merge ``intervals`` and report interior gaps with exact duration totals."""
    merged = merge_intervals(intervals)
    gaps = find_gaps(merged)
    return MergeReport(
        merged=tuple(merged),
        gaps=tuple(gaps),
        total_duration=sum((i.duration for i in merged), timedelta(0)),
        gap_duration=sum((g.duration for g in gaps), timedelta(0)),
    )
