"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d30b-209).

An :class:`Interval` covers ``[start, end)``: ``start`` is included, ``end`` is
not, and ``start`` must be strictly before ``end``.  Both bounds must be
timezone-aware datetimes with a zero UTC offset; they are normalised to
:data:`datetime.timezone.utc`.

``merge`` coalesces overlapping *and* touching intervals (``[a, b)`` and
``[b, c)`` become ``[a, c)``), ``intersect`` and ``subtract`` combine two
interval sets, ``gaps`` reports the exact uncovered stretches, and
``total_duration`` sums the covered time without double counting.  Every
function returns a tuple sorted by ``(start, end)``, so identical input always
yields identical output regardless of the input order.

Raw records are parsed strictly with :func:`parse_interval`: a mapping with
exactly the keys ``"start"`` and ``"end"``, each a UTC datetime or an ISO 8601
string such as ``2024-01-31T23:59:59Z`` or ``2024-01-31T23:59:59.5+00:00``.
Only the standard library is used.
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
    r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?(?:Z|\+00:00)",
    re.ASCII,
)
_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised when a timestamp, interval or record is malformed."""


def _require_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{name} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{name} must be timezone-aware")
    if offset != timedelta(0):
        raise IntervalError(f"{name} must be in UTC, got offset {offset}")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise IntervalError(f"start {start.isoformat()} must be before end {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeReport:
    """Merged coverage of an interval set with its internal gaps and totals."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta


def parse_timestamp(text: object) -> datetime:
    """Parse a strict ISO 8601 UTC timestamp (``Z`` or ``+00:00`` suffix)."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"malformed UTC timestamp: {text!r}")
    year, month, day, hour, minute, second, fraction = match.groups()
    micros = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second),
            micros, tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise IntervalError(f"out-of-range UTC timestamp {text!r}: {exc}") from None


def _coerce_bound(value: object, name: str) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    return _require_utc(value, name)


def parse_interval(record: object) -> Interval:
    """Build an :class:`Interval` from a mapping with exactly ``start`` and ``end``."""
    if not isinstance(record, Mapping):
        raise IntervalError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys, key=str)
        extra = sorted(keys - _RECORD_KEYS, key=str)
        raise IntervalError(f"record keys must be 'start' and 'end' (missing {missing}, extra {extra})")
    return Interval(_coerce_bound(record["start"], "start"), _coerce_bound(record["end"], "end"))


def parse_intervals(records: Iterable[object]) -> tuple[Interval, ...]:
    """Parse every record, reporting the index of the first malformed one."""
    _require_iterable(records, "records")
    parsed = []
    for index, record in enumerate(records):
        try:
            parsed.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"record {index}: {exc}") from None
    return tuple(parsed)


def _require_iterable(value: object, name: str) -> None:
    if isinstance(value, (str, bytes, Mapping, Interval)) or not isinstance(value, Iterable):
        raise IntervalError(f"{name} must be an iterable of intervals, got {type(value).__name__}")


def _checked(intervals: Iterable[Interval], name: str) -> list[Interval]:
    _require_iterable(intervals, name)
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(f"{name}[{index}] must be an Interval, got {type(item).__name__}")
    return items


def _merge_sorted(items: list[Interval]) -> tuple[Interval, ...]:
    merged: list[Interval] = []
    for item in sorted(items):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def merge(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Coalesce overlapping and touching intervals into a sorted disjoint tuple."""
    return _merge_sorted(_checked(intervals, "intervals"))


def intersect(left: Iterable[Interval], right: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``."""
    a = _merge_sorted(_checked(left, "left"))
    b = _merge_sorted(_checked(right, "right"))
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


def subtract(left: Iterable[Interval], right: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the time covered by ``left`` but not by ``right``."""
    a = _merge_sorted(_checked(left, "left"))
    b = _merge_sorted(_checked(right, "right"))
    result: list[Interval] = []
    j = 0
    for item in a:
        cursor = item.start
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < item.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)


def gaps(intervals: Iterable[Interval], within: Interval | None = None) -> tuple[Interval, ...]:
    """Return the uncovered stretches between intervals.

    Without ``within`` only the gaps between the first start and the last end
    are reported.  With ``within`` the gaps inside that window are reported,
    including any leading or trailing uncovered time.
    """
    merged = _merge_sorted(_checked(intervals, "intervals"))
    if within is not None:
        if not isinstance(within, Interval):
            raise IntervalError(f"within must be an Interval, got {type(within).__name__}")
        return subtract([within], merged)
    return tuple(
        Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])
    )


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total covered time, counting overlaps once."""
    return sum((item.duration for item in merge(intervals)), timedelta(0))


def summarize(intervals: Iterable[Interval]) -> MergeReport:
    """Merge ``intervals`` and report internal gaps with covered/uncovered totals."""
    merged = merge(intervals)
    holes = gaps(merged)
    return MergeReport(
        merged=merged,
        gaps=holes,
        covered=sum((item.duration for item in merged), timedelta(0)),
        uncovered=sum((item.duration for item in holes), timedelta(0)),
    )
