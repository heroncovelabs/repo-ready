"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library (variant d30a-239).  An :class:`Interval` covers
``[start, end)``: it contains ``start`` but not ``end``.  Both bounds must be
timezone-aware UTC :class:`~datetime.datetime` values with ``start < end``.

Records can be parsed from mappings with exactly the keys ``start`` and
``end``, each an ISO 8601 UTC timestamp such as ``2026-01-02T03:04:05Z`` or
``2026-01-02T03:04:05.250+00:00``.

Every set operation first normalises its inputs: intervals are sorted by
``(start, end)`` and overlapping or touching intervals are coalesced, so the
results are always sorted, disjoint and non-adjacent regardless of input
order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "MergeReport",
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
    r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?(Z|\+00:00)",
    re.ASCII,
)
_RECORD_KEYS = frozenset({"start", "end"})


def _check_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{name} must be timezone-aware")
    if offset != timedelta(0):
        raise ValueError(f"{name} must be in UTC, got offset {offset}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open interval ``[start, end)`` of UTC timestamps."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _check_utc(self.start, "start")
        end = _check_utc(self.end, "end")
        if start >= end:
            raise ValueError(f"start {start.isoformat()} must be before end {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeReport:
    """The merged coverage of some intervals and the gaps between them."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta


def parse_timestamp(text: object) -> datetime:
    """Parse a strict ISO 8601 UTC timestamp ending in ``Z`` or ``+00:00``."""
    if not isinstance(text, str):
        raise TypeError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid UTC timestamp: {text!r}")
    year, month, day, hour, minute, second = (int(part) for part in match.groups()[:6])
    fraction = match.group(7) or ""
    microsecond = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return datetime(
            year, month, day, hour, minute, second, microsecond, tzinfo=timezone.utc
        )
    except ValueError as exc:
        raise ValueError(f"invalid UTC timestamp: {text!r}: {exc}") from None


def parse_interval(record: object) -> Interval:
    """Build an :class:`Interval` from a ``{"start": ..., "end": ...}`` mapping."""
    if not isinstance(record, Mapping):
        raise TypeError(f"interval record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys, key=str)
        extra = sorted(keys - _RECORD_KEYS, key=str)
        raise ValueError(f"interval record keys invalid: missing={missing} extra={extra}")
    return Interval(parse_timestamp(record["start"]), parse_timestamp(record["end"]))


def parse_intervals(records: Iterable[object]) -> list[Interval]:
    """Parse every record, naming the index of the first malformed one."""
    records = _check_iterable(records, "records")
    intervals = []
    for index, record in enumerate(records):
        try:
            intervals.append(parse_interval(record))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
    return intervals


def _check_iterable(items: object, name: str) -> list[object]:
    if isinstance(items, (str, bytes, Mapping)) or not isinstance(items, Iterable):
        raise TypeError(f"{name} must be a non-string iterable")
    return list(items)


def _check_intervals(items: Iterable[Interval], name: str) -> list[Interval]:
    intervals = _check_iterable(items, name)
    for index, item in enumerate(intervals):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, got {type(item).__name__}"
            )
    return intervals  # type: ignore[return-value]


def _merge_checked(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for interval in sorted(intervals):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return merged


def merge(intervals: Iterable[Interval]) -> list[Interval]:
    """Coalesce overlapping and touching intervals into a sorted disjoint list."""
    return _merge_checked(_check_intervals(intervals, "intervals"))


def _gaps_between(merged: list[Interval]) -> list[Interval]:
    return [Interval(left.end, right.start) for left, right in zip(merged, merged[1:])]


def _total(intervals: Iterable[Interval]) -> timedelta:
    return sum((interval.duration for interval in intervals), timedelta(0))


def gaps(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the uncovered intervals between the first start and last end."""
    return _gaps_between(merge(intervals))


def intersect(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Return the timestamps covered by both ``left`` and ``right``."""
    a = merge(_check_intervals(left, "left"))
    b = merge(_check_intervals(right, "right"))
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
    """Return the timestamps covered by ``base`` but not by ``removed``."""
    a = merge(_check_intervals(base, "base"))
    b = merge(_check_intervals(removed, "removed"))
    result: list[Interval] = []
    j = 0
    for interval in a:
        cursor = interval.start
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < interval.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            k += 1
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return result


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the length of the union of ``intervals``; overlaps count once."""
    return _total(merge(intervals))


def summarize(intervals: Iterable[Interval]) -> MergeReport:
    """Merge ``intervals`` and report the gaps and the exact duration totals."""
    merged = merge(intervals)
    holes = _gaps_between(merged)
    return MergeReport(
        merged=tuple(merged),
        gaps=tuple(holes),
        covered=_total(merged),
        gap_total=_total(holes),
    )
