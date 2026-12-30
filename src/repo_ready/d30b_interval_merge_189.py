"""Merge, intersect, and subtract half-open UTC timestamp intervals (variant d30b-189).

Intervals are half-open ``[start, end)`` with timezone-aware UTC endpoints and a
strictly positive length. Touching intervals (one ends exactly where the next
starts) merge into one, so a gap is only reported for a positive stretch of
uncovered time. Every result is sorted by ``(start, end)`` and normalised to
``datetime.timezone.utc``, which makes output deterministic regardless of
input order or the UTC ``tzinfo`` implementation used by the caller.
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
    "parse_intervals",
    "parse_timestamp",
    "subtract_intervals",
    "summarize",
    "total_duration",
]

_ZERO = timedelta(0)
_RECORD_KEYS = frozenset({"start", "end"})
_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]{1,6}))?(?:Z|\+00:00)"
)


class IntervalError(ValueError):
    """Raised when a timestamp, interval, or interval record is malformed."""


def _require_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{name} must be timezone-aware UTC, got naive {value.isoformat()}")
    if offset != _ZERO:
        raise IntervalError(f"{name} must be UTC, got offset {value.isoformat()}")
    return value.replace(tzinfo=timezone.utc, fold=0)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open ``[start, end)`` span of UTC time with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise IntervalError(
                f"start must be before end, got [{start.isoformat()}, {end.isoformat()})"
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
    covered: timedelta
    gap_total: timedelta


def parse_timestamp(text: str) -> datetime:
    """Parse ``YYYY-MM-DDTHH:MM:SS[.ffffff]`` followed by ``Z`` or ``+00:00``."""
    if not isinstance(text, str):
        raise TypeError(f"timestamp must be a str, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(
            f"invalid UTC timestamp {text!r}; expected YYYY-MM-DDTHH:MM:SS[.ffffff]Z"
        )
    year, month, day, hour, minute, second, fraction = match.groups()
    microsecond = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return datetime(
            int(year),
            int(month),
            int(day),
            int(hour),
            int(minute),
            int(second),
            microsecond,
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise IntervalError(f"invalid UTC timestamp {text!r}: {exc}") from None


def parse_interval(record: Mapping[str, str]) -> Interval:
    """Build an interval from a record with exactly the keys ``start`` and ``end``."""
    if not isinstance(record, Mapping):
        raise TypeError(f"interval record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        unexpected = sorted(repr(key) for key in keys - _RECORD_KEYS)
        raise IntervalError(
            f"interval record must have keys 'start' and 'end' "
            f"(missing: {missing}, unexpected: {unexpected})"
        )
    return Interval(parse_timestamp(record["start"]), parse_timestamp(record["end"]))


def parse_intervals(records: Iterable[Mapping[str, str]]) -> tuple[Interval, ...]:
    """Parse records in input order, naming the index of the first bad record."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    intervals = []
    for index, record in enumerate(records):
        try:
            intervals.append(parse_interval(record))
        except (TypeError, IntervalError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
    return tuple(intervals)


def _collect(intervals: Iterable[Interval], name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise TypeError(f"{name}[{index}] must be an Interval, got {type(item).__name__}")
    return items


def _merge(items: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for item in sorted(items):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Union overlapping and touching intervals into sorted disjoint intervals."""
    return tuple(_merge(_collect(intervals, "intervals")))


def find_gaps(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the uncovered intervals strictly between the merged intervals."""
    return summarize(intervals).gaps


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the covered time, counting overlapping stretches once."""
    return summarize(intervals).covered


def summarize(intervals: Iterable[Interval]) -> MergeReport:
    """Merge intervals and report the gaps and both duration totals."""
    merged = tuple(_merge(_collect(intervals, "intervals")))
    gaps = tuple(Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:]))
    return MergeReport(
        merged=merged,
        gaps=gaps,
        covered=sum((item.duration for item in merged), _ZERO),
        gap_total=sum((gap.duration for gap in gaps), _ZERO),
    )


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``."""
    a = _merge(_collect(left, "left"))
    b = _merge(_collect(right, "right"))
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
    base: Iterable[Interval], removal: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by ``base`` but not by ``removal``."""
    pieces = _merge(_collect(base, "base"))
    cuts = _merge(_collect(removal, "removal"))
    result: list[Interval] = []
    j = 0
    for piece in pieces:
        cursor = piece.start
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < piece.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < piece.end:
            result.append(Interval(cursor, piece.end))
    return tuple(result)
