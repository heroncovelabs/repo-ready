"""Merge, intersect, and subtract half-open UTC timestamp intervals (variant d30a-229).

Every interval is half-open, ``[start, end)``, with timezone-aware UTC
endpoints and ``start < end``. Intervals that touch (``a.end == b.start``)
are merged because together they cover a contiguous range with no gap.

All results are returned sorted by ``(start, end)`` so output is
deterministic regardless of input order. Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "IntervalReport",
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
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"T([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]{1,6}))?Z"
)
_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised when a timestamp, interval, or record is malformed."""


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise IntervalError(f"{field} must be timezone-aware UTC, got naive datetime")
    if value.utcoffset() != timedelta(0):
        raise IntervalError(f"{field} must be UTC, got offset {value.utcoffset()}")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open ``[start, end)`` interval between two UTC datetimes."""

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
class IntervalReport:
    """Merged coverage of a set of intervals with gaps and duration totals."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta

    @property
    def span(self) -> Interval | None:
        """The smallest interval containing all input, or ``None`` if empty."""
        if not self.merged:
            return None
        return Interval(self.merged[0].start, self.merged[-1].end)


def parse_timestamp(text: str) -> datetime:
    """Parse ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z`` into an aware UTC datetime."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"invalid UTC timestamp: {text!r}")
    year, month, day, hour, minute, second, fraction = match.groups()
    micros = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return datetime(
            int(year),
            int(month),
            int(day),
            int(hour),
            int(minute),
            int(second),
            micros,
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise IntervalError(f"invalid UTC timestamp: {text!r} ({exc})") from None


def parse_interval(record: object) -> Interval:
    """Build an :class:`Interval` from ``{"start": ..., "end": ...}``.

    Endpoint values must be timestamp strings accepted by
    :func:`parse_timestamp`. Missing or unexpected keys are rejected.
    """
    if not isinstance(record, Mapping):
        raise IntervalError(f"interval record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    missing = sorted(_RECORD_KEYS - keys, key=str)
    if missing:
        raise IntervalError(f"interval record missing keys: {', '.join(missing)}")
    extra = sorted(keys - _RECORD_KEYS, key=repr)
    if extra:
        raise IntervalError(f"interval record has unexpected keys: {', '.join(map(repr, extra))}")
    return Interval(parse_timestamp(record["start"]), parse_timestamp(record["end"]))


def parse_intervals(records: Iterable[object]) -> list[Interval]:
    """Parse a sequence of records, reporting the index of the first bad one."""
    result: list[Interval] = []
    for index, record in enumerate(_as_iterable(records, "records")):
        try:
            result.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"record {index}: {exc}") from None
    return result


def _as_iterable(values: object, name: str) -> Iterable[object]:
    if isinstance(values, (str, bytes, Mapping, Interval)) or not isinstance(values, Iterable):
        raise IntervalError(f"{name} must be an iterable of intervals, got {type(values).__name__}")
    return values


def _checked(intervals: Iterable[Interval], name: str) -> list[Interval]:
    items = list(_as_iterable(intervals, name))
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(
                f"{name}[{index}] must be an Interval, got {type(item).__name__}"
            )
    return sorted(items)


def merge(intervals: Iterable[Interval]) -> list[Interval]:
    """Coalesce overlapping or touching intervals into a sorted disjoint list."""
    merged: list[Interval] = []
    for item in _checked(intervals, "intervals"):
        if merged and item.start <= merged[-1].end:
            last = merged[-1]
            if item.end > last.end:
                merged[-1] = Interval(last.start, item.end)
        else:
            merged.append(item)
    return merged


def gaps(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the uncovered intervals between the merged input, in order."""
    merged = merge(intervals)
    return [Interval(a.end, b.start) for a, b in zip(merged, merged[1:])]


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Total time covered by the union of ``intervals`` (overlaps counted once)."""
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
    for item in merge(base):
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


def summarize(intervals: Iterable[Interval]) -> IntervalReport:
    """Merge ``intervals`` and report gaps plus covered and gap durations."""
    merged = merge(intervals)
    holes = [Interval(a.end, b.start) for a, b in zip(merged, merged[1:])]
    return IntervalReport(
        merged=tuple(merged),
        gaps=tuple(holes),
        covered=sum((item.duration for item in merged), timedelta(0)),
        gap_total=sum((item.duration for item in holes), timedelta(0)),
    )
