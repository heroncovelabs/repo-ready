"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library (variant d30a-119).  An :class:`Interval` covers
``[start, end)``: it includes ``start`` and excludes ``end``, so intervals
that merely touch (``a.end == b.start``) share no instant and leave no gap.

Inputs are iterables whose items are :class:`Interval` objects or mappings
with exactly the keys ``start`` and ``end``.  Each bound is either an aware
:class:`~datetime.datetime` with a zero UTC offset or a string in the strict
form ``YYYY-MM-DDTHH:MM:SS[.ffffff]`` followed by ``Z`` or ``+00:00``.
Anything else, including empty intervals (``start == end``), raises
:class:`IntervalError`.

Every result is sorted by start and merged, so output does not depend on the
input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "MergeResult",
    "format_timestamp",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "parse_timestamp",
    "subtract_intervals",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,6}))?"
    r"(?:Z|\+00:00)"
)
_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised for a malformed timestamp, interval record or input collection."""


def parse_timestamp(text: str) -> datetime:
    """Parse a strict ISO 8601 UTC timestamp into an aware ``datetime``."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"malformed UTC timestamp: {text!r}")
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
        raise IntervalError(f"out-of-range UTC timestamp: {text!r}") from exc


def format_timestamp(moment: datetime) -> str:
    """Render a UTC ``datetime`` as ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z``."""
    moment = _as_utc(moment, "timestamp")
    text = moment.strftime("%Y-%m-%dT%H:%M:%S")
    if moment.microsecond:
        text += f".{moment.microsecond:06d}"
    return text + "Z"


def _as_utc(value: object, label: str) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    if not isinstance(value, datetime):
        raise IntervalError(
            f"{label} must be a datetime or string, got {type(value).__name__}"
        )
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{label} must be timezone-aware: {value!r}")
    if offset != timedelta(0):
        raise IntervalError(f"{label} must be in UTC: {value!r}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _as_utc(self.start, "start")
        end = _as_utc(self.end, "end")
        if start >= end:
            raise IntervalError(
                f"interval start must be before end: "
                f"{format_timestamp(start)} >= {format_timestamp(end)}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    def to_dict(self) -> dict[str, str]:
        return {"start": format_timestamp(self.start), "end": format_timestamp(self.end)}


@dataclass(frozen=True)
class MergeResult:
    """Merged coverage of some intervals plus the gaps between them."""

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta
    gap_total: timedelta

    @property
    def span(self) -> Interval | None:
        """The smallest interval covering everything, or ``None`` if empty."""
        if not self.intervals:
            return None
        return Interval(self.intervals[0].start, self.intervals[-1].end)


def parse_interval(record: Interval | Mapping[str, object]) -> Interval:
    """Validate one record: an :class:`Interval` or a ``start``/``end`` mapping."""
    if isinstance(record, Interval):
        return record
    if not isinstance(record, Mapping):
        raise IntervalError(
            f"interval record must be a mapping, got {type(record).__name__}"
        )
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(map(repr, keys - _RECORD_KEYS))
        raise IntervalError(
            f"interval record needs exactly 'start' and 'end' "
            f"(missing: {missing}, unexpected: {extra})"
        )
    return Interval(record["start"], record["end"])


def _parse_all(
    records: Iterable[Interval | Mapping[str, object]], label: str
) -> list[Interval]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise IntervalError(
            f"{label} must be an iterable of interval records, "
            f"got {type(records).__name__}"
        )
    parsed = []
    for index, record in enumerate(records):
        try:
            parsed.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"{label}[{index}]: {exc}") from exc
    return parsed


def _merge(intervals: list[Interval]) -> tuple[Interval, ...]:
    merged: list[Interval] = []
    for current in sorted(intervals):
        if merged and current.start <= merged[-1].end:
            if current.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, current.end)
        else:
            merged.append(current)
    return tuple(merged)


def _total(intervals: Iterable[Interval]) -> timedelta:
    return sum((interval.duration for interval in intervals), timedelta(0))


def merge_intervals(records: Iterable[Interval | Mapping[str, object]]) -> MergeResult:
    """Merge overlapping or touching intervals and report the gaps between them."""
    merged = _merge(_parse_all(records, "intervals"))
    gaps = tuple(
        Interval(left.end, right.start) for left, right in zip(merged, merged[1:])
    )
    return MergeResult(
        intervals=merged, gaps=gaps, total=_total(merged), gap_total=_total(gaps)
    )


def total_duration(records: Iterable[Interval | Mapping[str, object]]) -> timedelta:
    """Return the time covered by the union of the intervals (overlaps count once)."""
    return merge_intervals(records).total


def intersect_intervals(
    left: Iterable[Interval | Mapping[str, object]],
    right: Iterable[Interval | Mapping[str, object]],
) -> tuple[Interval, ...]:
    """Return the instants covered by both collections, merged and sorted."""
    left_merged = _merge(_parse_all(left, "left"))
    right_merged = _merge(_parse_all(right, "right"))
    result: list[Interval] = []
    i = j = 0
    while i < len(left_merged) and j < len(right_merged):
        start = max(left_merged[i].start, right_merged[j].start)
        end = min(left_merged[i].end, right_merged[j].end)
        if start < end:
            result.append(Interval(start, end))
        if left_merged[i].end <= right_merged[j].end:
            i += 1
        else:
            j += 1
    return tuple(result)


def subtract_intervals(
    base: Iterable[Interval | Mapping[str, object]],
    removed: Iterable[Interval | Mapping[str, object]],
) -> tuple[Interval, ...]:
    """Return the instants covered by ``base`` but not by ``removed``."""
    base_merged = _merge(_parse_all(base, "base"))
    removed_merged = _merge(_parse_all(removed, "removed"))
    result: list[Interval] = []
    j = 0
    for interval in base_merged:
        cursor = interval.start
        while j < len(removed_merged) and removed_merged[j].end <= cursor:
            j += 1
        k = j
        while k < len(removed_merged) and removed_merged[k].start < interval.end:
            cut = removed_merged[k]
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            k += 1
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return tuple(result)
