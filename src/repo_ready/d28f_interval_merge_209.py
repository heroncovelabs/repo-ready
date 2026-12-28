"""Merge, intersect and subtract half-open UTC timestamp intervals.

An :class:`Interval` covers ``[start, end)``: ``start`` is included and
``end`` is not, so ``[09:00, 10:00)`` and ``[10:00, 11:00)`` touch without
overlapping and merge into ``[09:00, 11:00)`` with no gap between them.

Both bounds must be timezone-aware datetimes with a zero UTC offset and
``start`` must be strictly before ``end``; empty intervals are rejected.
Records may be given as :class:`Interval` instances, ``(start, end)`` pairs or
mappings with ``"start"`` and ``"end"`` keys, where each bound is a
``datetime`` or an ISO 8601 string such as ``"2024-01-01T00:00:00Z"``.
Malformed records raise :class:`IntervalError`.

Every operation returns a sorted tuple of disjoint, non-adjacent intervals,
so results are deterministic regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "IntervalRecord",
    "MergeReport",
    "coerce_interval",
    "gaps",
    "intersect",
    "merge",
    "subtract",
    "summarize",
    "total_duration",
]

_ZERO = timedelta(0)


class IntervalError(ValueError):
    """Raised for malformed interval records or timestamps."""


def _parse_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip())
        except ValueError as exc:
            raise IntervalError(f"{field} is not an ISO 8601 timestamp: {value!r}") from exc
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime or ISO 8601 string, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{field} must be timezone-aware UTC, got naive {value.isoformat()}")
    if offset != _ZERO:
        raise IntervalError(f"{field} must have a zero UTC offset, got {value.isoformat()}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open ``[start, end)`` span between two UTC timestamps.

    Bounds are validated and normalized to ``timezone.utc`` on construction.
    Instances order by ``(start, end)``.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _parse_timestamp(self.start, "start")
        end = _parse_timestamp(self.end, "end")
        if start >= end:
            raise IntervalError(f"start must be before end, got [{start.isoformat()}, {end.isoformat()})")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    def contains(self, moment: datetime) -> bool:
        """Return whether ``moment`` lies in ``[start, end)``."""
        moment = _parse_timestamp(moment, "moment")
        return self.start <= moment < self.end

    def overlaps(self, other: Interval) -> bool:
        """Return whether the two intervals share at least one instant."""
        return self.start < other.end and other.start < self.end


IntervalRecord = Interval | tuple[object, object] | list[object] | Mapping[str, object]


def coerce_interval(record: object) -> Interval:
    """Build an :class:`Interval` from an interval, pair or mapping record."""
    if isinstance(record, Interval):
        return record
    if isinstance(record, Mapping):
        missing = [key for key in ("start", "end") if key not in record]
        if missing:
            raise IntervalError(f"interval record is missing key(s): {', '.join(missing)}")
        extra = sorted(str(key) for key in record if key not in ("start", "end"))
        if extra:
            raise IntervalError(f"interval record has unexpected key(s): {', '.join(extra)}")
        return Interval(record["start"], record["end"])
    if isinstance(record, (tuple, list)):
        if len(record) != 2:
            raise IntervalError(f"interval pair must have exactly 2 items, got {len(record)}")
        return Interval(record[0], record[1])
    raise IntervalError(f"unsupported interval record type: {type(record).__name__}")


def _coerce_all(records: Iterable[object]) -> list[Interval]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise IntervalError("intervals must be an iterable of interval records")
    return [coerce_interval(record) for record in records]


def merge(records: Iterable[IntervalRecord]) -> tuple[Interval, ...]:
    """Union overlapping and touching intervals into a sorted disjoint tuple."""
    merged: list[Interval] = []
    for interval in sorted(_coerce_all(records)):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return tuple(merged)


def intersect(left: Iterable[IntervalRecord], right: Iterable[IntervalRecord]) -> tuple[Interval, ...]:
    """Return the instants covered by both ``left`` and ``right``."""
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


def subtract(left: Iterable[IntervalRecord], right: Iterable[IntervalRecord]) -> tuple[Interval, ...]:
    """Return the instants covered by ``left`` but not by ``right``."""
    removals = merge(right)
    result: list[Interval] = []
    j = 0
    for interval in merge(left):
        cursor = interval.start
        while j < len(removals) and removals[j].end <= cursor:
            j += 1
        k = j
        while k < len(removals) and removals[k].start < interval.end:
            if removals[k].start > cursor:
                result.append(Interval(cursor, removals[k].start))
            cursor = max(cursor, removals[k].end)
            k += 1
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return tuple(result)


def gaps(records: Iterable[IntervalRecord], within: IntervalRecord | None = None) -> tuple[Interval, ...]:
    """Return the uncovered spans between the merged intervals.

    Without ``within`` only interior gaps are reported.  With a ``within``
    window the result is the part of that window not covered by any interval,
    including leading and trailing gaps.
    """
    merged = merge(records)
    if within is not None:
        return subtract([coerce_interval(within)], merged)
    return tuple(Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:]))


def total_duration(records: Iterable[IntervalRecord]) -> timedelta:
    """Return the length of the union, counting overlapping time once."""
    return sum((interval.duration for interval in merge(records)), _ZERO)


@dataclass(frozen=True)
class MergeReport:
    """Merged coverage, interior gaps and their duration totals."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta

    @property
    def span(self) -> Interval | None:
        """The smallest interval enclosing all coverage, or ``None`` if empty."""
        if not self.merged:
            return None
        return Interval(self.merged[0].start, self.merged[-1].end)


def summarize(records: Iterable[IntervalRecord], within: IntervalRecord | None = None) -> MergeReport:
    """Merge ``records`` and report gaps and totals, optionally clipped to ``within``."""
    merged = merge(records)
    if within is not None:
        merged = intersect(merged, [coerce_interval(within)])
    found = gaps(merged, within)
    return MergeReport(
        merged=merged,
        gaps=found,
        covered=total_duration(merged),
        uncovered=sum((gap.duration for gap in found), _ZERO),
    )
