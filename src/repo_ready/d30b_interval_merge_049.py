"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d30b-049).

An :class:`Interval` covers ``[start, end)``: ``start`` is included, ``end`` is
not, so ``[09:00, 10:00)`` and ``[10:00, 11:00)`` touch without overlapping and
merge into ``[09:00, 11:00)``.  Both bounds must be timezone-aware datetimes
with a zero UTC offset and ``start`` must be strictly before ``end``; empty or
reversed intervals are rejected rather than silently dropped.

Raw records are accepted through :func:`parse_interval` and
:func:`parse_intervals`: either a mapping with exactly the keys ``"start"`` and
``"end"`` or a two-item list/tuple.  Bounds may be datetimes or strict ISO 8601
strings ``YYYY-MM-DDTHH:MM:SS[.ffffff]`` followed by ``Z`` or ``+00:00``.

Every operation returns a new list of disjoint, non-touching intervals sorted
by start, so identical input always yields identical output.  Only the
standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "MergeReport",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "merge_report",
    "parse_interval",
    "parse_intervals",
    "parse_timestamp",
    "subtract_intervals",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]{1,6}))?(?:Z|\+00:00)"
)
_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised for malformed timestamps, intervals or interval records."""


def _require_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise IntervalError(f"{name} must be timezone-aware UTC, got naive {value!r}")
    if value.utcoffset() != timedelta(0):
        raise IntervalError(f"{name} must have a zero UTC offset, got {value.isoformat()}")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """Half-open UTC interval ``[start, end)`` with ``start < end``."""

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
    """Parse a strict ISO 8601 UTC timestamp such as ``2024-01-31T09:30:00Z``."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"malformed UTC timestamp: {text!r}")
    year, month, day, hour, minute, second, fraction = match.groups()
    microsecond = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second),
            microsecond, tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise IntervalError(f"out-of-range UTC timestamp {text!r}: {exc}") from None


def _coerce_bound(value: object, name: str) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    return _require_utc(value, name)


def parse_interval(record: object) -> Interval:
    """Build an :class:`Interval` from a ``{"start", "end"}`` mapping or a pair."""
    if isinstance(record, Interval):
        return record
    if isinstance(record, Mapping):
        keys = set(record)
        if keys != _RECORD_KEYS:
            raise IntervalError(
                f"interval record must have exactly keys 'end' and 'start', got {sorted(map(repr, keys))}"
            )
        start, end = record["start"], record["end"]
    elif isinstance(record, (list, tuple)):
        if len(record) != 2:
            raise IntervalError(f"interval pair must have 2 items, got {len(record)}")
        start, end = record
    else:
        raise IntervalError(f"unsupported interval record type {type(record).__name__}")
    return Interval(_coerce_bound(start, "start"), _coerce_bound(end, "end"))


def parse_intervals(records: Iterable[object]) -> list[Interval]:
    """Parse every record, reporting the index of the first malformed one."""
    result = []
    for index, record in enumerate(_iterate(records, "records")):
        try:
            result.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"record {index}: {exc}") from None
    return result


def _iterate(values: Iterable[object], name: str) -> Iterable[object]:
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise IntervalError(f"{name} must be an iterable of intervals, got {type(values).__name__}")
    return values


def _checked(intervals: Iterable[Interval], name: str) -> list[Interval]:
    result = []
    for index, value in enumerate(_iterate(intervals, name)):
        if not isinstance(value, Interval):
            raise IntervalError(
                f"{name}[{index}] must be an Interval, got {type(value).__name__}"
            )
        result.append(value)
    return result


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Union of ``intervals``: sorted, with overlapping or touching ones combined."""
    merged: list[Interval] = []
    for current in sorted(_checked(intervals, "intervals")):
        if merged and current.start <= merged[-1].end:
            if current.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, current.end)
        else:
            merged.append(current)
    return merged


def intersect_intervals(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Time covered by both ``left`` and ``right``."""
    a = merge_intervals(_checked(left, "left"))
    b = merge_intervals(_checked(right, "right"))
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
    """Time covered by ``base`` but not by ``removed``."""
    cuts = merge_intervals(_checked(removed, "removed"))
    result: list[Interval] = []
    j = 0
    for interval in merge_intervals(_checked(base, "base")):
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
    return result


def find_gaps(intervals: Iterable[Interval], within: Interval | None = None) -> list[Interval]:
    """Uncovered spans between merged ``intervals``.

    Without ``within`` only the gaps strictly between the first start and the
    last end are reported.  With ``within`` the gaps inside that window are
    reported, including any leading or trailing uncovered span.
    """
    merged = merge_intervals(intervals)
    if within is None:
        return [Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])]
    if not isinstance(within, Interval):
        raise IntervalError(f"within must be an Interval, got {type(within).__name__}")
    return subtract_intervals([within], merged)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Length of the union of ``intervals``; overlaps are counted once."""
    return sum((interval.duration for interval in merge_intervals(intervals)), timedelta(0))


def merge_report(intervals: Iterable[Interval], within: Interval | None = None) -> MergeReport:
    """Merged coverage, gaps (see :func:`find_gaps`) and their duration totals."""
    merged = merge_intervals(intervals)
    gaps = find_gaps(merged, within)
    if within is not None:
        merged = intersect_intervals(merged, [within])
    return MergeReport(
        merged=tuple(merged),
        gaps=tuple(gaps),
        covered=total_duration(merged),
        gap_total=total_duration(gaps),
    )
