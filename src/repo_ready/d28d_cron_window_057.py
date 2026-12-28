"""Firing counts and overlap windows of two 5-field cron schedules (d28d-057).

An expression holds ``minute hour day-of-month month day-of-week``, separated
by spaces or tabs.  Each field is a comma-separated list of ``*``, ``N`` or
``A-B``; ``*`` and ``A-B`` may carry a ``/STEP``.  Numbers have one or two
ASCII digits and ``STEP`` is from 1 to the field's maximum.  Day-of-week runs
from 0 to 7, where both 0 and 7 mean Sunday.  Names (``JAN``, ``MON``), macros
(``@daily``) and other extensions are rejected.

As in Vixie cron, when neither day field starts with ``*`` a date matches if
either one matches; otherwise it has to match both.

Intervals are half-open, ``[start, end)``, given as UTC datetimes and at most
:data:`MAX_INTERVAL` long; ``start == end`` is an empty interval.  Every
invalid input raises :class:`CronWindowError`.  Only the standard library is
used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

__all__ = [
    "MAX_INTERVAL",
    "CronSchedule",
    "CronWindowError",
    "OverlapReport",
    "OverlapWindow",
    "compare_schedules",
    "firing_times",
    "parse_cron",
]

MAX_INTERVAL = timedelta(days=366)

_ONE_MINUTE = timedelta(minutes=1)
# (CronSchedule attribute, lowest value, highest value), in expression order.
_FIELDS = (
    ("minutes", 0, 59),
    ("hours", 0, 23),
    ("days_of_month", 1, 31),
    ("months", 1, 12),
    ("days_of_week", 0, 7),
)
_ITEM_RE = re.compile(
    r"(?:(?P<star>\*)|(?P<first>[0-9]{1,2})(?:-(?P<last>[0-9]{1,2}))?)"
    r"(?:/(?P<step>[0-9]{1,2}))?"
)


class CronWindowError(ValueError):
    """An expression, schedule or interval is invalid."""


@dataclass(frozen=True)
class CronSchedule:
    """The values matched by each field; Sunday is stored as 0.

    ``either_day`` selects "day-of-month or day-of-week" instead of "and".
    """

    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    either_day: bool

    def __post_init__(self) -> None:
        for name, low, high in _FIELDS:
            values = getattr(self, name)
            if name == "days_of_week":
                high = 6
            if not isinstance(values, frozenset) or not values:
                raise CronWindowError(f"{name} must be a non-empty frozenset")
            if any(type(v) is not int or not low <= v <= high for v in values):
                raise CronWindowError(f"{name} values must be integers from {low} to {high}")
        if not isinstance(self.either_day, bool):
            raise CronWindowError("either_day must be a bool")

    def matches_date(self, day: date) -> bool:
        """Tell whether the schedule fires at all on ``day``."""
        if day.month not in self.months:
            return False
        in_month = day.day in self.days_of_month
        in_week = day.isoweekday() % 7 in self.days_of_week
        if self.either_day:
            return in_month or in_week
        return in_month and in_week


@dataclass(frozen=True)
class OverlapWindow:
    """A maximal run of consecutive minutes in which both schedules fire.

    ``end`` is exclusive and never later than the end of the interval.
    """

    start: datetime
    end: datetime


@dataclass(frozen=True)
class OverlapReport:
    """Result of :func:`compare_schedules`; ``windows`` are in time order."""

    first_count: int
    second_count: int
    overlap_count: int
    windows: tuple[OverlapWindow, ...]


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression."""
    if not isinstance(expression, str):
        raise CronWindowError("expression must be a string")
    fields = re.split(r"[ \t]+", expression.strip(" \t"))
    if len(fields) != len(_FIELDS) or not all(fields):
        raise CronWindowError(f"expression must have 5 fields: {expression!r}")
    values = {
        name: _parse_field(text, name, low, high)
        for text, (name, low, high) in zip(fields, _FIELDS)
    }
    values["days_of_week"] = frozenset(v % 7 for v in values["days_of_week"])
    either_day = not (fields[2].startswith("*") or fields[4].startswith("*"))
    return CronSchedule(either_day=either_day, **values)


def firing_times(
    schedule: str | CronSchedule, start: datetime, end: datetime
) -> tuple[datetime, ...]:
    """Return the instants in ``[start, end)`` at which ``schedule`` fires."""
    if not isinstance(schedule, CronSchedule):
        schedule = parse_cron(schedule)
    start, end = _validate_interval(start, end)
    times = []
    for ordinal in range(start.toordinal(), end.toordinal() + 1):
        day = date.fromordinal(ordinal)
        if not schedule.matches_date(day):
            continue
        for hour in sorted(schedule.hours):
            for minute in sorted(schedule.minutes):
                instant = datetime(day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc)
                if start <= instant < end:
                    times.append(instant)
    return tuple(times)


def compare_schedules(
    first: str | CronSchedule,
    second: str | CronSchedule,
    start: datetime,
    end: datetime,
) -> OverlapReport:
    """Count the firings of two schedules in ``[start, end)`` and their overlap."""
    first_times = firing_times(first, start, end)
    second_times = firing_times(second, start, end)
    shared = sorted(set(first_times).intersection(second_times))
    end = end.astimezone(timezone.utc)
    windows: list[OverlapWindow] = []
    for instant in shared:
        # Clip to ``end``; this also avoids overflowing past datetime.max.
        stop = instant + min(_ONE_MINUTE, end - instant)
        if windows and windows[-1].end == instant:
            windows[-1] = OverlapWindow(windows[-1].start, stop)
        else:
            windows.append(OverlapWindow(instant, stop))
    return OverlapReport(len(first_times), len(second_times), len(shared), tuple(windows))


def _parse_field(text: str, name: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        match = _ITEM_RE.fullmatch(item)
        if match is None:
            raise CronWindowError(f"invalid {name} item: {item!r}")
        star, first, last, step = match.group("star", "first", "last", "step")
        if step is not None and not star and last is None:
            raise CronWindowError(f"{name} step needs '*' or a range: {item!r}")
        begin = low if star else int(first)
        stop = high if star else int(last if last is not None else first)
        stride = 1 if step is None else int(step)
        if not low <= begin <= stop <= high or not 1 <= stride <= high:
            raise CronWindowError(f"{name} item out of range: {item!r}")
        values.update(range(begin, stop + 1, stride))
    return frozenset(values)


def _validate_interval(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    for name, value in (("start", start), ("end", end)):
        if not isinstance(value, datetime) or value.utcoffset() != timedelta(0):
            raise CronWindowError(f"{name} must be a UTC datetime")
    start = start.astimezone(timezone.utc)
    end = end.astimezone(timezone.utc)
    if end < start:
        raise CronWindowError("end must not be before start")
    if end - start > MAX_INTERVAL:
        raise CronWindowError(f"interval must be at most {MAX_INTERVAL.days} days")
    return start, end
