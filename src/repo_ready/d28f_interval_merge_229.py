"""Merge, intersect and subtract half-open UTC timestamp intervals.

An :class:`Interval` is the half-open range ``[start, end)`` between two
timezone-aware UTC datetimes, with ``start`` strictly before ``end``.  Because
the end is exclusive, ``[a, b)`` and ``[b, c)`` touch without overlapping and
:func:`merge` coalesces them into ``[a, c)``; no gap is reported between them.

Every set operation accepts any iterable of intervals in any order and returns
a tuple of disjoint, non-adjacent intervals sorted by start, so results are
deterministic regardless of input order.  Raw records (mappings with
``"start"`` and ``"end"`` ISO 8601 strings or datetimes) are converted with
:func:`parse_interval`.  Malformed input raises :class:`IntervalError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_ZERO = timedelta(0)


class IntervalError(ValueError):
    """Raised for malformed intervals or interval records."""


def _as_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{name} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{name} must be timezone-aware: {value.isoformat()}")
    if offset != _ZERO:
        raise IntervalError(f"{name} must be in UTC: {value.isoformat()}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """Half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _as_utc(self.start, "start")
        end = _as_utc(self.end, "end")
        if start >= end:
            raise IntervalError(
                f"start must be before end: {start.isoformat()} >= {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeReport:
    """Union of a set of intervals together with the gaps inside its span."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta
    gap_total: timedelta


def _parse_timestamp(value: object, name: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise IntervalError(f"{name} is not an ISO 8601 timestamp: {value!r}") from exc
    return _as_utc(value, name)


def parse_interval(record: Mapping[str, object]) -> Interval:
    """Build an :class:`Interval` from a ``{"start": ..., "end": ...}`` record.

    Values may be datetimes or ISO 8601 strings with an explicit UTC offset
    (``Z`` or ``+00:00``).  Extra keys are rejected so typos are not ignored.
    """
    if not isinstance(record, Mapping):
        raise IntervalError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    missing = sorted({"start", "end"} - keys)
    if missing:
        raise IntervalError(f"record is missing key(s): {', '.join(missing)}")
    extra = sorted(str(key) for key in keys - {"start", "end"})
    if extra:
        raise IntervalError(f"record has unexpected key(s): {', '.join(extra)}")
    return Interval(
        _parse_timestamp(record["start"], "start"),
        _parse_timestamp(record["end"], "end"),
    )


def _sorted(intervals: Iterable[Interval]) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)):
        raise IntervalError("intervals must be an iterable of Interval objects")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(
                f"intervals[{index}] must be an Interval, got {type(item).__name__}"
            )
    return sorted(items)


def merge(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Coalesce overlapping and adjacent intervals into a sorted disjoint tuple."""
    merged: list[Interval] = []
    for item in _sorted(intervals):
        if merged and item.start <= merged[-1].end:
            last = merged[-1]
            if item.end > last.end:
                merged[-1] = Interval(last.start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def gaps(
    intervals: Iterable[Interval], within: Interval | None = None
) -> tuple[Interval, ...]:
    """Return the uncovered stretches between intervals.

    Without ``within`` only gaps between the first start and the last end are
    reported.  With ``within`` the gaps are taken over that whole window,
    including any leading or trailing stretch.
    """
    if within is None:
        merged = merge(intervals)
        return tuple(
            Interval(left.end, right.start) for left, right in zip(merged, merged[1:])
        )
    if not isinstance(within, Interval):
        raise IntervalError(f"within must be an Interval, got {type(within).__name__}")
    return subtract([within], intervals)


def intersect(
    left: Iterable[Interval], right: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the stretches covered by both ``left`` and ``right``."""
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
    return tuple(result)


def subtract(
    base: Iterable[Interval], removed: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the stretches covered by ``base`` but not by ``removed``."""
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
    return tuple(result)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the length of the union of ``intervals`` (overlaps counted once)."""
    return sum((item.duration for item in merge(intervals)), _ZERO)


def summarize(intervals: Iterable[Interval]) -> MergeReport:
    """Merge ``intervals`` and report the gaps and totals in one pass."""
    merged = merge(intervals)
    holes = gaps(merged)
    return MergeReport(
        merged=merged,
        gaps=holes,
        total=sum((item.duration for item in merged), _ZERO),
        gap_total=sum((item.duration for item in holes), _ZERO),
    )
