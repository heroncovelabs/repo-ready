"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An interval ``[start, end)`` contains ``start`` but
not ``end`` and must be non-empty (``start < end``).  Interval records may be:

- an :class:`Interval`;
- a two-item ``(start, end)`` tuple or list;
- a mapping with ``start`` and ``end`` keys.

Each timestamp is a timezone-aware :class:`~datetime.datetime` or an ISO 8601
string (``Z`` suffix allowed) whose UTC offset is zero.  Naive timestamps,
non-UTC offsets, empty or reversed intervals and any other malformed record
raise :class:`ValueError` naming the offending record's index.

Every function returns intervals sorted by start, so results are
deterministic regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "MergeResult",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "subtract_intervals",
    "total_duration",
]


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open interval ``[start, end)`` of UTC timestamps."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        for field in ("start", "end"):
            value = getattr(self, field)
            if not isinstance(value, datetime):
                raise ValueError(f"{field} must be a datetime, got {type(value).__name__}")
            if value.utcoffset() != timedelta(0):
                raise ValueError(f"{field} must be a UTC timestamp, got {value.isoformat()}")
            object.__setattr__(self, field, value.replace(tzinfo=timezone.utc))
        if self.start >= self.end:
            raise ValueError(
                f"start must be before end, got [{self.start.isoformat()}, {self.end.isoformat()})"
            )

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeResult:
    """Merged intervals, the gaps between them and their duration totals."""

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta
    gap_total: timedelta


def _parse_timestamp(value: object) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.strip())
        except ValueError:
            raise ValueError(f"invalid ISO 8601 timestamp: {value!r}") from None
    raise ValueError(f"timestamp must be a datetime or ISO string, got {type(value).__name__}")


def parse_interval(record: object) -> Interval:
    """Validate one interval record and return it as an :class:`Interval`."""
    if isinstance(record, Interval):
        return record
    if isinstance(record, Mapping):
        if "start" not in record or "end" not in record:
            raise ValueError("interval mapping needs 'start' and 'end' keys")
        start, end = record["start"], record["end"]
    elif isinstance(record, (tuple, list)):
        if len(record) != 2:
            raise ValueError(f"interval sequence needs 2 items, got {len(record)}")
        start, end = record
    else:
        raise ValueError(f"unsupported interval record type: {type(record).__name__}")
    return Interval(_parse_timestamp(start), _parse_timestamp(end))


def _parse_all(records: Iterable[object]) -> list[Interval]:
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must be an iterable of interval records")
    intervals = []
    for index, record in enumerate(records):
        try:
            intervals.append(parse_interval(record))
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from None
    return intervals


def _union(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for interval in sorted(intervals):
        if merged and interval.start <= merged[-1].end:
            last = merged[-1]
            if interval.end > last.end:
                merged[-1] = Interval(last.start, interval.end)
        else:
            merged.append(interval)
    return merged


def merge_intervals(records: Iterable[object]) -> MergeResult:
    """Union overlapping or touching intervals and report the gaps between them."""
    merged = _union(_parse_all(records))
    gaps = tuple(Interval(a.end, b.start) for a, b in zip(merged, merged[1:]))
    return MergeResult(
        intervals=tuple(merged),
        gaps=gaps,
        total=sum((i.duration for i in merged), timedelta(0)),
        gap_total=sum((g.duration for g in gaps), timedelta(0)),
    )


def intersect_intervals(left: Iterable[object], right: Iterable[object]) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``."""
    a, b = _union(_parse_all(left)), _union(_parse_all(right))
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


def subtract_intervals(base: Iterable[object], removed: Iterable[object]) -> tuple[Interval, ...]:
    """Return the time covered by ``base`` but not by ``removed``."""
    cuts = _union(_parse_all(removed))
    result: list[Interval] = []
    for interval in _union(_parse_all(base)):
        cursor = interval.start
        for cut in cuts:
            if cut.end <= cursor:
                continue
            if cut.start >= interval.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = cut.end
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return tuple(result)


def total_duration(records: Iterable[object]) -> timedelta:
    """Return the time covered by ``records``, counting overlaps once."""
    return merge_intervals(records).total
