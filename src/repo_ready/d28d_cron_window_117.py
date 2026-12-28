"""Firing counts and overlap windows for two 5-field cron schedules (variant d28d-117).

``parse_cron`` turns a classic ``minute hour day-of-month month day-of-week``
expression into a :class:`CronSchedule`.  Each field accepts ``*``, single
values, ranges (``a-b``), steps (``*/s``, ``a-b/s``, ``a/s``) and comma lists of
those; day-of-week runs ``0``-``7`` with both ``0`` and ``7`` meaning Sunday.
As in Vixie cron, when both day fields are restricted (neither starts with
``*``) a day matches if *either* field matches.

``firing_times`` lists the whole-minute firings of a schedule inside the
half-open UTC interval ``[start, end)``, and ``compare_schedules`` counts the
firings of two schedules over that interval and merges their coincident
minutes into contiguous :class:`OverlapWindow` runs.  Intervals must be
timezone-aware UTC and at most :data:`MAX_INTERVAL` long.  All results are
returned in ascending chronological order.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

__all__ = [
    "MAX_INTERVAL",
    "CronSchedule",
    "CronWindowReport",
    "OverlapWindow",
    "compare_schedules",
    "firing_times",
    "parse_cron",
]

MAX_INTERVAL = timedelta(days=366)
_MINUTE = timedelta(minutes=1)
_NUMBER_RE = re.compile(r"[0-9]+")
# (name, lowest value, highest value) for each of the five fields, in order.
_FIELD_SPECS: tuple[tuple[str, int, int], ...] = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day-of-month", 1, 31),
    ("month", 1, 12),
    ("day-of-week", 0, 7),
)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; every value tuple is sorted ascending."""

    expression: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    day_or: bool

    def matches_day(self, day: date) -> bool:
        """Return whether the schedule may fire on ``day``."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.weekday() + 1) % 7 in self.days_of_week
        return dom_ok or dow_ok if self.day_or else dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Return whether the schedule fires exactly at UTC ``moment``."""
        moment = _require_utc(moment, "moment")
        return (
            moment.second == 0
            and moment.microsecond == 0
            and moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )


@dataclass(frozen=True)
class OverlapWindow:
    """A run of consecutive minutes ``[start, end)`` where both schedules fire."""

    start: datetime
    end: datetime

    @property
    def firings(self) -> int:
        """Number of coincident firing minutes in the window."""
        return (self.end - self.start) // _MINUTE


@dataclass(frozen=True)
class CronWindowReport:
    """Firing counts of two schedules and their overlap over ``[start, end)``."""

    start: datetime
    end: datetime
    first_count: int
    second_count: int
    overlap_count: int
    windows: tuple[OverlapWindow, ...]


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron ``expression``.

    Raises ``TypeError`` for a non-string and ``ValueError`` for a malformed
    expression or an out-of-range value.
    """
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be a string, got {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != len(_FIELD_SPECS):
        raise ValueError(f"cron expression must have 5 fields, got {len(fields)}: {expression!r}")
    minutes, hours, days_of_month, months, days_of_week = (
        _parse_field(text, *spec) for text, spec in zip(fields, _FIELD_SPECS)
    )
    days_of_week = {value % 7 for value in days_of_week}
    return CronSchedule(
        expression=" ".join(fields),
        minutes=tuple(sorted(minutes)),
        hours=tuple(sorted(hours)),
        days_of_month=tuple(sorted(days_of_month)),
        months=tuple(sorted(months)),
        days_of_week=tuple(sorted(days_of_week)),
        day_or=not fields[2].startswith("*") and not fields[4].startswith("*"),
    )


def firing_times(
    schedule: CronSchedule | str, start: datetime, end: datetime
) -> tuple[datetime, ...]:
    """Return every UTC minute in ``[start, end)`` at which ``schedule`` fires."""
    schedule = _coerce_schedule(schedule, "schedule")
    start, end = _validate_interval(start, end)
    first = _ceil_minute(start)
    times: list[datetime] = []
    day = first.date()
    while day <= end.date():
        if schedule.matches_day(day):
            for hour in schedule.hours:
                for minute in schedule.minutes:
                    moment = datetime(day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc)
                    if first <= moment < end:
                        times.append(moment)
        day += timedelta(days=1)
    return tuple(times)


def compare_schedules(
    first: CronSchedule | str, second: CronSchedule | str, start: datetime, end: datetime
) -> CronWindowReport:
    """Count firings of both schedules in ``[start, end)`` and their overlap windows."""
    first = _coerce_schedule(first, "first")
    second = _coerce_schedule(second, "second")
    start, end = _validate_interval(start, end)
    first_times = firing_times(first, start, end)
    second_times = firing_times(second, start, end)
    shared = sorted(set(first_times).intersection(second_times))
    return CronWindowReport(
        start=start,
        end=end,
        first_count=len(first_times),
        second_count=len(second_times),
        overlap_count=len(shared),
        windows=_merge_windows(shared),
    )


def _parse_field(text: str, name: str, low: int, high: int) -> set[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise ValueError(f"empty list item in {name} field {text!r}")
        base, has_step, step_text = item.partition("/")
        step = _parse_number(step_text, name, 1, high) if has_step else 1
        if base == "*":
            first, last = low, high
        elif "-" in base:
            first_text, _, last_text = base.partition("-")
            first = _parse_number(first_text, name, low, high)
            last = _parse_number(last_text, name, low, high)
            if first > last:
                raise ValueError(f"reversed range {base!r} in {name} field")
        else:
            first = _parse_number(base, name, low, high)
            last = high if has_step else first
        values.update(range(first, last + 1, step))
    return values


def _parse_number(text: str, name: str, low: int, high: int) -> int:
    if not _NUMBER_RE.fullmatch(text):
        raise ValueError(f"invalid {name} value {text!r}")
    value = int(text)
    if not low <= value <= high:
        raise ValueError(f"{name} value {value} outside {low}-{high}")
    return value


def _coerce_schedule(schedule: CronSchedule | str, name: str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    if isinstance(schedule, str):
        return parse_cron(schedule)
    raise TypeError(f"{name} must be a CronSchedule or cron string, got {type(schedule).__name__}")


def _require_utc(moment: datetime, name: str) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(moment).__name__}")
    offset = moment.utcoffset()
    if offset is None:
        raise ValueError(f"{name} must be timezone-aware")
    if offset != timedelta(0):
        raise ValueError(f"{name} must be in UTC, got offset {offset}")
    return moment.astimezone(timezone.utc)


def _validate_interval(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    start = _require_utc(start, "start")
    end = _require_utc(end, "end")
    if end < start:
        raise ValueError("end must not be before start")
    if end - start > MAX_INTERVAL:
        raise ValueError(f"interval longer than {MAX_INTERVAL.days} days")
    return start, end


def _ceil_minute(moment: datetime) -> datetime:
    floored = moment.replace(second=0, microsecond=0)
    return floored if floored == moment else floored + _MINUTE


def _merge_windows(times: list[datetime]) -> tuple[OverlapWindow, ...]:
    windows: list[OverlapWindow] = []
    for moment in times:
        if windows and windows[-1].end == moment:
            windows[-1] = OverlapWindow(windows[-1].start, moment + _MINUTE)
        else:
            windows.append(OverlapWindow(moment, moment + _MINUTE))
    return tuple(windows)
