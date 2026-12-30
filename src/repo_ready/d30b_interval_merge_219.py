"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library (variant d30b-219).  An :class:`Interval` covers
``[start, end)``: it includes ``start`` and excludes ``end``, so intervals
that merely touch (one ends where the next starts) do not overlap but are
joined by :func:`merge_intervals` without a gap between them.

Intervals may be given as :class:`Interval` objects or as mappings with
exactly the keys ``start`` and ``end``.  Each bound is either a timezone-aware
:class:`~datetime.datetime` at UTC offset zero or a strict ISO 8601 string
``YYYY-MM-DDTHH:MM:SS[.f{1,6}]`` followed by ``Z`` or ``+00:00``.  Anything
else (naive or non-UTC datetimes, other formats, out-of-range fields, empty
or reversed intervals, missing or unknown keys) raises
:class:`IntervalError`.

Every function returns intervals merged and sorted by start, so results do
not depend on input order.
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
    r"(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"T(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]{1,6}))?"
    r"(?:Z|\+00:00)"
)

_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised for a malformed timestamp, interval or interval record."""


def parse_timestamp(value: str | datetime) -> datetime:
    """Return ``value`` as an aware UTC datetime, validating it strictly."""
    if isinstance(value, datetime):
        offset = value.utcoffset()
        if offset is None:
            raise IntervalError(f"datetime must be timezone-aware: {value!r}")
        if offset != timedelta(0):
            raise IntervalError(f"datetime must be in UTC: {value!r}")
        return value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        raise IntervalError(
            f"timestamp must be a string or datetime, got {type(value).__name__}"
        )
    match = _TIMESTAMP_RE.fullmatch(value)
    if match is None:
        raise IntervalError(f"invalid UTC timestamp: {value!r}")
    fraction = match["fraction"] or ""
    try:
        return datetime(
            int(match["year"]),
            int(match["month"]),
            int(match["day"]),
            int(match["hour"]),
            int(match["minute"]),
            int(match["second"]),
            int(fraction.ljust(6, "0")),
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise IntervalError(f"invalid UTC timestamp: {value!r} ({exc})") from None


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", parse_timestamp(self.start))
        object.__setattr__(self, "end", parse_timestamp(self.end))
        if self.start >= self.end:
            raise IntervalError(
                f"interval start must be before end: "
                f"{self.start.isoformat()} >= {self.end.isoformat()}"
            )

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class IntervalReport:
    """Merged coverage of some intervals, the gaps between them, and totals."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta


def parse_interval(record: Interval | Mapping[str, object]) -> Interval:
    """Return ``record`` as an :class:`Interval`, validating it strictly."""
    if isinstance(record, Interval):
        return record
    if not isinstance(record, Mapping):
        raise IntervalError(
            f"interval must be an Interval or mapping, got {type(record).__name__}"
        )
    keys = set(record)
    missing = sorted(_RECORD_KEYS - keys)
    if missing:
        raise IntervalError(f"interval record missing keys: {missing}")
    unknown = keys - _RECORD_KEYS
    if unknown:
        names = sorted(map(repr, unknown))
        raise IntervalError(f"interval record has unknown keys: {names}")
    return Interval(record["start"], record["end"])  # type: ignore[arg-type]


def merge_intervals(
    intervals: Iterable[Interval | Mapping[str, object]],
) -> list[Interval]:
    """Union ``intervals`` into sorted, non-overlapping, non-touching intervals."""
    if isinstance(intervals, (str, bytes, Mapping)) or not isinstance(
        intervals, Iterable
    ):
        raise IntervalError("intervals must be an iterable of intervals")
    merged: list[Interval] = []
    for current in sorted(parse_interval(item) for item in intervals):
        if merged and current.start <= merged[-1].end:
            if current.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, current.end)
        else:
            merged.append(current)
    return merged


def intersect_intervals(
    left: Iterable[Interval | Mapping[str, object]],
    right: Iterable[Interval | Mapping[str, object]],
) -> list[Interval]:
    """Return the time covered by both ``left`` and ``right``."""
    a, b = merge_intervals(left), merge_intervals(right)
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
        start = interval.start
        while j < len(cuts) and cuts[j].end <= start:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < interval.end:
            if cuts[k].start > start:
                result.append(Interval(start, cuts[k].start))
            start = max(start, cuts[k].end)
            k += 1
        if start < interval.end:
            result.append(Interval(start, interval.end))
    return result


def find_gaps(
    intervals: Iterable[Interval | Mapping[str, object]],
    window: Interval | Mapping[str, object] | None = None,
) -> list[Interval]:
    """Return the uncovered stretches between ``intervals``.

    Without ``window`` only gaps between the first start and the last end are
    reported; with it, every part of ``window`` not covered is a gap.
    """
    merged = merge_intervals(intervals)
    if window is not None:
        return subtract_intervals([parse_interval(window)], merged)
    return [
        Interval(previous.end, following.start)
        for previous, following in zip(merged, merged[1:])
    ]


def total_duration(intervals: Iterable[Interval | Mapping[str, object]]) -> timedelta:
    """Return the total time covered, counting overlapping time once."""
    return sum((item.duration for item in merge_intervals(intervals)), timedelta(0))


def summarize_intervals(
    intervals: Iterable[Interval | Mapping[str, object]],
    window: Interval | Mapping[str, object] | None = None,
) -> IntervalReport:
    """Merge ``intervals`` and report their gaps and duration totals.

    With ``window``, coverage is clipped to it and gaps span all of it.
    """
    merged = merge_intervals(intervals)
    if window is not None:
        merged = intersect_intervals(merged, [parse_interval(window)])
    gaps = find_gaps(merged, window)
    return IntervalReport(
        merged=tuple(merged),
        gaps=tuple(gaps),
        covered=total_duration(merged),
        gap_total=total_duration(gaps),
    )
