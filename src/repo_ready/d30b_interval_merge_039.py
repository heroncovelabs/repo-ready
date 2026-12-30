"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: it
includes ``start`` and excludes ``end``, so ``[a, b)`` and ``[b, c)`` touch
without overlapping and merge into ``[a, c)``.  Both bounds must be
timezone-aware UTC :class:`~datetime.datetime` values and ``start`` must be
strictly before ``end``; empty intervals are rejected as malformed.

Records are accepted as :class:`Interval` instances or as mappings with
exactly the keys ``start`` and ``end``, each an aware UTC ``datetime`` or an
ISO-8601 string of the form ``YYYY-MM-DDTHH:MM:SS[.ffffff]`` followed by
``Z`` or ``+00:00``.  Anything else raises :class:`ValueError`.

Every function returns intervals sorted by ``start`` and merged, so results
are deterministic regardless of input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

__all__ = [
    "Interval",
    "IntervalReport",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "parse_timestamp",
    "subtract_intervals",
    "summarize_intervals",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?"
    r"(?:Z|\+00:00)"
)
_RECORD_KEYS = frozenset({"start", "end"})
_ZERO = timedelta(0)


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(f"{field} must be a datetime, got {value!r}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{field} must be timezone-aware UTC, got naive {value!r}")
    if offset != _ZERO:
        raise ValueError(f"{field} must be in UTC, got offset {offset}")
    return value


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        _require_utc(self.start, "start")
        _require_utc(self.end, "end")
        if self.start >= self.end:
            raise ValueError(
                f"start must be before end, got {self.start.isoformat()} "
                f">= {self.end.isoformat()}"
            )

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class IntervalReport:
    """Merged coverage of a set of intervals with the gaps between them."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta


def parse_timestamp(value: object, field: str = "timestamp") -> datetime:
    """Return an aware UTC datetime from a datetime or strict ISO-8601 string."""
    if isinstance(value, datetime):
        return _require_utc(value, field)
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO-8601 string, got {value!r}")
    if not _TIMESTAMP_RE.fullmatch(value):
        raise ValueError(f"{field} is not a UTC ISO-8601 timestamp: {value!r}")
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{field} is out of range: {value!r}") from None


def parse_interval(record: Interval | Mapping[str, object]) -> Interval:
    """Validate one record and return it as an :class:`Interval`."""
    if isinstance(record, Interval):
        return record
    if not isinstance(record, Mapping):
        raise ValueError(f"interval record must be a mapping, got {record!r}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys, key=str)
        extra = sorted(keys - _RECORD_KEYS, key=str)
        raise ValueError(
            f"interval record must have exactly 'start' and 'end' "
            f"(missing {missing}, unexpected {extra})"
        )
    return Interval(
        parse_timestamp(record["start"], "start"),
        parse_timestamp(record["end"], "end"),
    )


def _parse_all(records: Iterable[Interval | Mapping[str, object]]) -> list[Interval]:
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("intervals must be an iterable of records")
    return [parse_interval(record) for record in records]


def merge_intervals(
    records: Iterable[Interval | Mapping[str, object]],
) -> list[Interval]:
    """Return the sorted union of ``records``; touching intervals are joined."""
    merged: list[Interval] = []
    for interval in sorted(_parse_all(records)):
        if merged and interval.start <= merged[-1].end:
            last = merged[-1]
            if interval.end > last.end:
                merged[-1] = Interval(last.start, interval.end)
        else:
            merged.append(interval)
    return merged


def intersect_intervals(
    left: Iterable[Interval | Mapping[str, object]],
    right: Iterable[Interval | Mapping[str, object]],
) -> list[Interval]:
    """Return the time covered by both ``left`` and ``right``."""
    a = merge_intervals(left)
    b = merge_intervals(right)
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


def subtract_intervals(
    base: Iterable[Interval | Mapping[str, object]],
    removed: Iterable[Interval | Mapping[str, object]],
) -> list[Interval]:
    """Return the time covered by ``base`` but not by ``removed``."""
    cuts = merge_intervals(removed)
    result: list[Interval] = []
    j = 0
    for interval in merge_intervals(base):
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


def find_gaps(
    records: Iterable[Interval | Mapping[str, object]],
    window: Interval | Mapping[str, object] | None = None,
) -> list[Interval]:
    """Return the uncovered stretches between ``records``.

    Without ``window`` only the gaps between the first start and the last end
    are reported.  With ``window`` the result is every part of the window not
    covered, including leading and trailing gaps.
    """
    merged = merge_intervals(records)
    if window is not None:
        return subtract_intervals([parse_interval(window)], merged)
    return [
        Interval(previous.end, current.start)
        for previous, current in zip(merged, merged[1:])
    ]


def total_duration(records: Iterable[Interval | Mapping[str, object]]) -> timedelta:
    """Return the length of the union of ``records``; overlaps count once."""
    return sum((interval.duration for interval in merge_intervals(records)), _ZERO)


def summarize_intervals(
    records: Iterable[Interval | Mapping[str, object]],
    window: Interval | Mapping[str, object] | None = None,
) -> IntervalReport:
    """Return merged coverage, gaps and their totals.

    With ``window`` the coverage is clipped to the window first, so
    ``covered + uncovered`` equals the window duration.
    """
    merged = merge_intervals(records)
    if window is not None:
        merged = intersect_intervals(merged, [parse_interval(window)])
    gaps = find_gaps(merged, window)
    return IntervalReport(
        merged=tuple(merged),
        gaps=tuple(gaps),
        covered=total_duration(merged),
        uncovered=sum((gap.duration for gap in gaps), _ZERO),
    )
