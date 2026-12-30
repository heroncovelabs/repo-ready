"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d30a-169).

Every interval is ``[start, end)``: it contains ``start`` but not ``end``, and
``start`` must be strictly before ``end``. Timestamps must be timezone-aware
UTC datetimes; they are normalised to ``datetime.timezone.utc``. All results
are sorted by ``(start, end)`` and coalesced, so output is deterministic
regardless of input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "MergeReport",
    "format_timestamp",
    "gaps",
    "intersect",
    "merge",
    "parse_interval",
    "parse_intervals",
    "parse_timestamp",
    "subtract",
    "summarize",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,6}))?Z"
)
_RECORD_KEYS = frozenset({"start", "end"})


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{field} must be timezone-aware UTC")
    if offset != timedelta(0):
        raise ValueError(f"{field} must be UTC, got offset {offset}")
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
            raise ValueError(
                f"start must be before end: {format_timestamp(start)} >= "
                f"{format_timestamp(end)}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeReport:
    """Merged coverage of a set of intervals plus the gaps between them."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta
    gap_total: timedelta


def parse_timestamp(text: object) -> datetime:
    """Parse ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z`` into an aware UTC datetime."""
    if not isinstance(text, str):
        raise TypeError(f"timestamp must be a str, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"malformed UTC timestamp: {text!r}")
    year, month, day, hour, minute, second, fraction = match.groups()
    try:
        return datetime(
            int(year),
            int(month),
            int(day),
            int(hour),
            int(minute),
            int(second),
            int((fraction or "").ljust(6, "0")),
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise ValueError(f"invalid UTC timestamp {text!r}: {exc}") from None


def format_timestamp(value: datetime) -> str:
    """Format a UTC datetime as ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z``."""
    value = _require_utc(value, "timestamp")
    text = value.strftime("%Y-%m-%dT%H:%M:%S")
    if value.microsecond:
        text += f".{value.microsecond:06d}"
    return text + "Z"


def parse_interval(record: object) -> Interval:
    """Build an :class:`Interval` from a ``{"start": ..., "end": ...}`` mapping."""
    if not isinstance(record, Mapping):
        raise TypeError(f"interval record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(map(repr, keys - _RECORD_KEYS))
        raise ValueError(f"interval record keys invalid: missing={missing} extra={extra}")
    return Interval(parse_timestamp(record["start"]), parse_timestamp(record["end"]))


def parse_intervals(records: Iterable[object]) -> list[Interval]:
    """Parse every record; errors name the offending index."""
    _require_iterable(records, "records")
    intervals = []
    for index, record in enumerate(records):
        try:
            intervals.append(parse_interval(record))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
    return intervals


def _require_iterable(values: object, name: str) -> None:
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of intervals")


def _sorted_intervals(intervals: Iterable[Interval], name: str) -> list[Interval]:
    _require_iterable(intervals, name)
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise TypeError(f"{name}[{index}] must be an Interval, got {type(item).__name__}")
    return sorted(items)


def merge(intervals: Iterable[Interval]) -> list[Interval]:
    """Coalesce overlapping and touching intervals into a sorted disjoint list."""
    merged: list[Interval] = []
    for item in _sorted_intervals(intervals, "intervals"):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def gaps(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the uncovered intervals strictly between the merged coverage."""
    merged = merge(intervals)
    return [Interval(left.end, right.start) for left, right in zip(merged, merged[1:])]


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the length of the union, counting overlaps once."""
    return sum((item.duration for item in merge(intervals)), timedelta(0))


def intersect(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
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
    return result


def subtract(base: Iterable[Interval], removed: Iterable[Interval]) -> list[Interval]:
    """Return the time covered by ``base`` but not by ``removed``."""
    cuts = merge(removed)
    result: list[Interval] = []
    j = 0
    for item in merge(base):
        cursor = item.start
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < item.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return result


def summarize(intervals: Iterable[Interval]) -> MergeReport:
    """Merge ``intervals`` and report gaps and duration totals."""
    merged = merge(intervals)
    gap_list = [Interval(left.end, right.start) for left, right in zip(merged, merged[1:])]
    return MergeReport(
        merged=tuple(merged),
        gaps=tuple(gap_list),
        total=sum((item.duration for item in merged), timedelta(0)),
        gap_total=sum((item.duration for item in gap_list), timedelta(0)),
    )
