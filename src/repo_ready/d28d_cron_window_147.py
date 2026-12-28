"""Compare two 5-field cron schedules over a bounded UTC interval.

Pure standard library.  :func:`parse_cron` turns an expression of the form
``minute hour day-of-month month day-of-week`` into a :class:`CronSchedule`.
Each field accepts ``*``, single values, ranges ``a-b``, steps ``*/n``,
``a-b/n`` and ``a/n``, and comma-separated lists of those.  Day of week runs
from 0 to 7 where both 0 and 7 mean Sunday.  Names (``MON``, ``JAN``) and
macros (``@daily``) are rejected.

As in classic cron, when both day-of-month and day-of-week are restricted
(neither starts with ``*``) a day matches if *either* field matches;
otherwise both must match.

:func:`compare_schedules` counts the firings of each schedule within the
half-open interval ``[start, end)`` and groups the minutes on which both fire
into contiguous :class:`OverlapWindow` runs.  Datetimes must be timezone-aware
UTC and the interval may span at most :data:`MAX_INTERVAL`.  All results are
sorted chronologically, so the output is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

__all__ = [
    "MAX_INTERVAL",
    "CronParseError",
    "CronSchedule",
    "CronWindowReport",
    "OverlapWindow",
    "compare_schedules",
    "firing_times",
    "parse_cron",
]

#: Longest interval accepted by :func:`firing_times` and :func:`compare_schedules`.
MAX_INTERVAL = timedelta(days=366)

_MINUTE = timedelta(minutes=1)

#: ``(name, lowest, highest)`` for each of the five fields, in order.
_FIELDS = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day-of-month", 1, 31),
    ("month", 1, 12),
    ("day-of-week", 0, 7),
)


class CronParseError(ValueError):
    """Raised when a cron expression is malformed."""


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; day-of-week uses 0 for Sunday."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    day_of_month_restricted: bool
    day_of_week_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return whether the schedule fires on ``day`` at all."""
        if day.month not in self.months:
            return False
        dom_match = day.day in self.days_of_month
        dow_match = (day.weekday() + 1) % 7 in self.days_of_week
        if self.day_of_month_restricted and self.day_of_week_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        """Return whether the schedule fires at the minute of ``moment``."""
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )


@dataclass(frozen=True)
class OverlapWindow:
    """A run of consecutive minutes on which both schedules fire.

    ``end`` is exclusive: one minute after the last shared firing.
    """

    start: datetime
    end: datetime

    @property
    def minutes(self) -> int:
        """Number of shared firings in the window."""
        return int((self.end - self.start) / _MINUTE)


@dataclass(frozen=True)
class CronWindowReport:
    """Firing counts and overlap windows of two schedules over an interval."""

    start: datetime
    end: datetime
    first_count: int
    second_count: int
    shared_count: int
    windows: tuple[OverlapWindow, ...]


def _parse_number(text: str, name: str, low: int, high: int) -> int:
    if not text.isascii() or not text.isdigit():
        raise CronParseError(f"{name}: {text!r} is not a non-negative integer")
    value = int(text)
    if not low <= value <= high:
        raise CronParseError(f"{name}: {value} is outside {low}-{high}")
    return value


def _parse_field(text: str, name: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronParseError(f"{name}: empty list item in {text!r}")
        base, sep, step_text = item.partition("/")
        step = 1
        if sep:
            step = _parse_number(step_text, name, 1, high - low + 1)
        if base == "*":
            first, last = low, high
        elif "-" in base:
            first_text, _, last_text = base.partition("-")
            first = _parse_number(first_text, name, low, high)
            last = _parse_number(last_text, name, low, high)
            if first > last:
                raise CronParseError(f"{name}: range {base!r} is reversed")
        else:
            first = _parse_number(base, name, low, high)
            last = high if sep else first
        values.update(range(first, last + 1, step))
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression, raising :class:`CronParseError`."""
    if not isinstance(expression, str):
        raise CronParseError(
            f"expression must be a string, got {type(expression).__name__}"
        )
    fields = expression.split()
    if len(fields) != len(_FIELDS):
        raise CronParseError(
            f"expected {len(_FIELDS)} fields, got {len(fields)} in {expression!r}"
        )
    minutes, hours, days_of_month, months, days_of_week = (
        _parse_field(text, name, low, high)
        for text, (name, low, high) in zip(fields, _FIELDS)
    )
    if 7 in days_of_week:
        days_of_week = (days_of_week - {7}) | {0}
    return CronSchedule(
        expression=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=days_of_week,
        day_of_month_restricted=not fields[2].startswith("*"),
        day_of_week_restricted=not fields[4].startswith("*"),
    )


def _coerce(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def _check_interval(start: datetime, end: datetime) -> None:
    for label, value in (("start", start), ("end", end)):
        if not isinstance(value, datetime):
            raise TypeError(f"{label} must be a datetime, got {type(value).__name__}")
        offset = value.utcoffset()
        if offset is None:
            raise ValueError(f"{label} must be timezone-aware UTC")
        if offset:
            raise ValueError(f"{label} must be in UTC, got offset {offset}")
    if end < start:
        raise ValueError("end must not be before start")
    if end - start > MAX_INTERVAL:
        raise ValueError(f"interval exceeds the maximum of {MAX_INTERVAL.days} days")


def firing_times(
    schedule: CronSchedule | str, start: datetime, end: datetime
) -> list[datetime]:
    """Return every firing of ``schedule`` in ``[start, end)``, in order."""
    cron = _coerce(schedule)
    _check_interval(start, end)
    tz = start.tzinfo
    hours = sorted(cron.hours)
    minutes = sorted(cron.minutes)
    times: list[datetime] = []
    day = start.date()
    while day <= end.date():
        if cron.matches_day(day):
            for hour in hours:
                for minute in minutes:
                    moment = datetime(
                        day.year, day.month, day.day, hour, minute, tzinfo=tz
                    )
                    if start <= moment < end:
                        times.append(moment)
        day += timedelta(days=1)
    return times


def _group_windows(shared: list[datetime]) -> tuple[OverlapWindow, ...]:
    windows: list[OverlapWindow] = []
    for moment in shared:
        if windows and windows[-1].end == moment:
            windows[-1] = OverlapWindow(windows[-1].start, moment + _MINUTE)
        else:
            windows.append(OverlapWindow(moment, moment + _MINUTE))
    return tuple(windows)


def compare_schedules(
    first: CronSchedule | str,
    second: CronSchedule | str,
    start: datetime,
    end: datetime,
) -> CronWindowReport:
    """Count each schedule's firings in ``[start, end)`` and their overlaps."""
    first_times = firing_times(first, start, end)
    second_times = firing_times(second, start, end)
    shared = sorted(set(first_times).intersection(second_times))
    return CronWindowReport(
        start=start,
        end=end,
        first_count=len(first_times),
        second_count=len(second_times),
        shared_count=len(shared),
        windows=_group_windows(shared),
    )
