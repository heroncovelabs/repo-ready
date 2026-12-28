"""Merge, intersect, and subtract half-open UTC timestamp intervals (variant d28f-049).

Every interval is half-open, ``[start, end)``: it contains ``start`` but not
``end``. Intervals that merely touch (``a.end == b.start``) therefore do not
overlap, have an empty intersection, and merge into one contiguous interval
with no gap between them.

All timestamps must be timezone-aware UTC ``datetime`` values or ISO-8601
strings carrying a zero UTC offset (``Z`` or ``+00:00``). Results are always
normalised to ``datetime.timezone.utc`` and returned in ascending order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "MergeReport",
    "coerce_interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "merge_report",
    "parse_timestamp",
    "subtract_intervals",
    "total_duration",
]

_ZERO = timedelta(0)


class IntervalError(ValueError):
    """Raised when a timestamp or interval record is malformed."""


def parse_timestamp(value: object) -> datetime:
    """Return ``value`` as a UTC ``datetime``, rejecting naive or non-UTC input."""
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.strip())
        except ValueError as exc:
            raise IntervalError(f"invalid ISO-8601 timestamp: {value!r}") from exc
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise IntervalError(
            f"timestamp must be a datetime or ISO-8601 string, got {type(value).__name__}"
        )
    offset = parsed.utcoffset()
    if offset is None:
        raise IntervalError(f"timestamp must be timezone-aware: {value!r}")
    if offset != _ZERO:
        raise IntervalError(f"timestamp must be in UTC: {value!r}")
    return parsed.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = parse_timestamp(self.start)
        end = parse_timestamp(self.end)
        if start >= end:
            raise IntervalError(
                f"interval start must be before end: {start.isoformat()} >= {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    def overlaps(self, other: Interval) -> bool:
        return self.start < other.end and other.start < self.end

    def to_dict(self) -> dict[str, str]:
        return {"start": _format(self.start), "end": _format(self.end)}


@dataclass(frozen=True)
class MergeReport:
    """Merged intervals plus the exact gaps between them and duration totals."""

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta

    @property
    def span(self) -> Interval | None:
        """The smallest interval containing every merged interval, if any."""
        if not self.intervals:
            return None
        return Interval(self.intervals[0].start, self.intervals[-1].end)

    def to_dict(self) -> dict[str, object]:
        return {
            "intervals": [interval.to_dict() for interval in self.intervals],
            "gaps": [gap.to_dict() for gap in self.gaps],
            "covered_seconds": self.covered.total_seconds(),
            "uncovered_seconds": self.uncovered.total_seconds(),
        }


def coerce_interval(record: object) -> Interval:
    """Build an ``Interval`` from an ``Interval``, a ``(start, end)`` pair, or a mapping."""
    if isinstance(record, Interval):
        return record
    if isinstance(record, Mapping):
        missing = [key for key in ("start", "end") if key not in record]
        if missing:
            raise IntervalError(f"interval record missing key(s): {', '.join(missing)}")
        extra = sorted(str(key) for key in record if key not in ("start", "end"))
        if extra:
            raise IntervalError(f"interval record has unexpected key(s): {', '.join(extra)}")
        return Interval(record["start"], record["end"])
    if isinstance(record, (tuple, list)):
        if len(record) != 2:
            raise IntervalError(f"interval pair must have 2 items, got {len(record)}")
        return Interval(record[0], record[1])
    raise IntervalError(f"unsupported interval record type: {type(record).__name__}")


def merge_intervals(records: Iterable[object]) -> list[Interval]:
    """Return the union of ``records`` as sorted, disjoint, non-touching intervals."""
    if isinstance(records, (str, bytes, Mapping)):
        raise IntervalError("records must be an iterable of interval records")
    merged: list[Interval] = []
    for interval in sorted(coerce_interval(record) for record in records):
        if merged and interval.start <= merged[-1].end:
            last = merged[-1]
            if interval.end > last.end:
                merged[-1] = Interval(last.start, interval.end)
        else:
            merged.append(interval)
    return merged


def find_gaps(records: Iterable[object]) -> list[Interval]:
    """Return the uncovered intervals strictly between the merged ``records``."""
    return _gaps_between(merge_intervals(records))


def total_duration(records: Iterable[object]) -> timedelta:
    """Return the duration covered by ``records``, counting overlaps once."""
    return sum((interval.duration for interval in merge_intervals(records)), _ZERO)


def merge_report(records: Iterable[object]) -> MergeReport:
    """Merge ``records`` and report the gaps and covered/uncovered durations."""
    merged = merge_intervals(records)
    gaps = _gaps_between(merged)
    return MergeReport(
        intervals=tuple(merged),
        gaps=tuple(gaps),
        covered=sum((interval.duration for interval in merged), _ZERO),
        uncovered=sum((gap.duration for gap in gaps), _ZERO),
    )


def intersect_intervals(left: Iterable[object], right: Iterable[object]) -> list[Interval]:
    """Return the sorted, merged intersection of two interval collections."""
    left_merged = merge_intervals(left)
    right_merged = merge_intervals(right)
    result: list[Interval] = []
    i = j = 0
    while i < len(left_merged) and j < len(right_merged):
        a, b = left_merged[i], right_merged[j]
        start = max(a.start, b.start)
        end = min(a.end, b.end)
        if start < end:
            result.append(Interval(start, end))
        if a.end <= b.end:
            i += 1
        else:
            j += 1
    return result


def subtract_intervals(base: Iterable[object], remove: Iterable[object]) -> list[Interval]:
    """Return the parts of ``base`` not covered by ``remove``, sorted and merged."""
    removals = merge_intervals(remove)
    result: list[Interval] = []
    j = 0
    for interval in merge_intervals(base):
        cursor = interval.start
        while j < len(removals) and removals[j].end <= cursor:
            j += 1
        k = j
        while k < len(removals) and removals[k].start < interval.end:
            cut = removals[k]
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            k += 1
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return result


def _gaps_between(merged: list[Interval]) -> list[Interval]:
    return [Interval(left.end, right.start) for left, right in zip(merged, merged[1:])]


def _format(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")
