"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d30a-159).

Every interval is half-open, ``[start, end)``: it contains ``start`` but not
``end``. Two intervals that merely touch (``a.end == b.start``) therefore share
no instant, yet merging joins them without a gap. All results are returned as
tuples sorted by ``(start, end)`` so output never depends on input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "MergeResult",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "parse_timestamp",
    "subtract_intervals",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"T(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]{1,6}))?Z"
)
_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised when a timestamp, interval or record is malformed."""


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{field} must be timezone-aware UTC, got a naive datetime")
    if offset != timedelta(0):
        raise IntervalError(f"{field} must be UTC, got offset {offset}")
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
class MergeResult:
    """Merged coverage of a set of intervals plus the gaps between them."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta


def parse_timestamp(text: str) -> datetime:
    """Parse ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z`` into an aware UTC datetime."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"timestamp must look like YYYY-MM-DDTHH:MM:SSZ: {text!r}")
    fraction = match["fraction"] or ""
    try:
        return datetime(
            int(match["year"]),
            int(match["month"]),
            int(match["day"]),
            int(match["hour"]),
            int(match["minute"]),
            int(match["second"]),
            int(fraction.ljust(6, "0")) if fraction else 0,
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise IntervalError(f"timestamp out of range: {text!r} ({exc})") from None


def parse_interval(record: Mapping[str, object]) -> Interval:
    """Build an :class:`Interval` from a ``{"start": ..., "end": ...}`` record.

    Values may be timestamp strings or aware UTC datetimes; any other key is
    rejected so typos do not pass silently.
    """
    if not isinstance(record, Mapping):
        raise IntervalError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    missing = _RECORD_KEYS - keys
    if missing:
        raise IntervalError(f"record is missing keys: {sorted(missing)}")
    extra = keys - _RECORD_KEYS
    if extra:
        raise IntervalError(f"record has unexpected keys: {sorted(map(str, extra))}")
    bounds = {}
    for field in ("start", "end"):
        value = record[field]
        bounds[field] = parse_timestamp(value) if isinstance(value, str) else value
    return Interval(bounds["start"], bounds["end"])


def _sorted(intervals: Iterable[Interval], name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)) or not isinstance(intervals, Iterable):
        raise IntervalError(f"{name} must be an iterable of Interval")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(f"{name}[{index}] must be an Interval, got {type(item).__name__}")
    return sorted(items)


def _union(intervals: Iterable[Interval], name: str) -> list[Interval]:
    merged: list[Interval] = []
    for item in _sorted(intervals, name):
        if merged and item.start <= merged[-1].end:
            last = merged[-1]
            if item.end > last.end:
                merged[-1] = Interval(last.start, item.end)
        else:
            merged.append(item)
    return merged


def _total(intervals: Iterable[Interval]) -> timedelta:
    return sum((item.duration for item in intervals), timedelta(0))


def merge_intervals(intervals: Iterable[Interval]) -> MergeResult:
    """Union overlapping or touching intervals and report the gaps between them."""
    merged = _union(intervals, "intervals")
    gaps = [Interval(left.end, right.start) for left, right in zip(merged, merged[1:])]
    return MergeResult(
        merged=tuple(merged),
        gaps=tuple(gaps),
        covered=_total(merged),
        gap_total=_total(gaps),
    )


def find_gaps(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the uncovered spans strictly between the first start and last end."""
    return merge_intervals(intervals).gaps


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the time covered by the union of ``intervals`` (overlap counted once)."""
    return merge_intervals(intervals).covered


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants covered by both ``left`` and ``right``."""
    a = _union(left, "left")
    b = _union(right, "right")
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
    minuend: Iterable[Interval], subtrahend: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants covered by ``minuend`` but not by ``subtrahend``."""
    base = _union(minuend, "minuend")
    cuts = _union(subtrahend, "subtrahend")
    result: list[Interval] = []
    j = 0
    for item in base:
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
    return tuple(result)
