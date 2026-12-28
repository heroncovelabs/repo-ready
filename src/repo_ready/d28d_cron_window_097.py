"""Firing counts and overlap windows for two 5-field cron schedules (variant d28d-097).

Schedules use the classic numeric cron syntax ``minute hour day-of-month month
day-of-week``. Each field accepts ``*``, single values, ranges (``a-b``), steps
(``*/n`` or ``a-b/n``) and comma-separated lists of those. Day-of-week runs
from 0 (Sunday) to 7 (also Sunday). As in Vixie cron, when both day fields are
restricted (do not start with ``*``) a day matches if *either* field matches.

All evaluation happens over a half-open UTC interval ``[start, end)`` whose
length is capped at :data:`MAX_INTERVAL` so work stays bounded.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Iterator

__all__ = [
    "MAX_INTERVAL",
    "CronWindowError",
    "CronSchedule",
    "OverlapWindow",
    "CronWindowReport",
    "parse_cron",
    "firings",
    "compare_schedules",
]

MAX_INTERVAL = timedelta(days=366)

_MINUTE = timedelta(minutes=1)

# (name, lowest value, highest value) for each of the five fields.
_FIELD_SPECS: tuple[tuple[str, int, int], ...] = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day-of-month", 1, 31),
    ("month", 1, 12),
    ("day-of-week", 0, 7),
)


class CronWindowError(ValueError):
    """Raised when a cron expression or interval is invalid."""


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression with the set of allowed values per field."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return True if the schedule fires on ``day`` at some time."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


@dataclass(frozen=True)
class OverlapWindow:
    """A run of consecutive minutes ``[start, end)`` where both schedules fire."""

    start: datetime
    end: datetime

    @property
    def minutes(self) -> int:
        return (self.end - self.start) // _MINUTE


@dataclass(frozen=True)
class CronWindowReport:
    """Firing counts for two schedules and the windows where they coincide."""

    start: datetime
    end: datetime
    count_a: int
    count_b: int
    overlap_count: int
    windows: tuple[OverlapWindow, ...]


def _parse_int(text: str, name: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise CronWindowError(f"{name}: invalid number {text!r}")
    return int(text)


def _parse_field(text: str, name: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for part in text.split(","):
        if not part:
            raise CronWindowError(f"{name}: empty list item in {text!r}")
        base, has_step, step_text = part.partition("/")
        step = 1
        if has_step:
            step = _parse_int(step_text, name)
            if step < 1:
                raise CronWindowError(f"{name}: step must be positive in {part!r}")
        if base == "*":
            first, last = low, high
        elif "-" in base:
            first_text, _, last_text = base.partition("-")
            first = _parse_int(first_text, name)
            last = _parse_int(last_text, name)
            if first > last:
                raise CronWindowError(f"{name}: reversed range {base!r}")
        elif has_step:
            raise CronWindowError(f"{name}: step needs '*' or a range in {part!r}")
        else:
            first = last = _parse_int(base, name)
        if first < low or last > high:
            raise CronWindowError(f"{name}: {part!r} outside {low}-{high}")
        values.update(range(first, last + 1, step))
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field numeric cron expression, raising CronWindowError if malformed."""
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be str, got {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != len(_FIELD_SPECS):
        raise CronWindowError(f"expected 5 fields, got {len(fields)} in {expression!r}")
    minutes, hours, doms, months, dows = (
        _parse_field(text, name, low, high)
        for text, (name, low, high) in zip(fields, _FIELD_SPECS)
    )
    return CronSchedule(
        expression=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=frozenset(dow % 7 for dow in dows),
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _validate_interval(start: datetime, end: datetime) -> None:
    for label, value in (("start", start), ("end", end)):
        if not isinstance(value, datetime):
            raise TypeError(f"{label} must be a datetime, got {type(value).__name__}")
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise CronWindowError(f"{label} must be timezone-aware UTC")
    if end < start:
        raise CronWindowError("end must not be before start")
    if end - start > MAX_INTERVAL:
        raise CronWindowError(f"interval longer than {MAX_INTERVAL.days} days")


def _iter_firings(schedule: CronSchedule, start: datetime, end: datetime) -> Iterator[datetime]:
    hours = sorted(schedule.hours)
    minutes = sorted(schedule.minutes)
    day = start.date()
    while day <= end.date():
        if schedule.matches_day(day):
            for hour in hours:
                for minute in minutes:
                    moment = datetime.combine(day, time(hour, minute), tzinfo=timezone.utc)
                    if start <= moment < end:
                        yield moment
        day += timedelta(days=1)


def firings(schedule: CronSchedule | str, start: datetime, end: datetime) -> list[datetime]:
    """Return the sorted UTC firing times of ``schedule`` within ``[start, end)``."""
    if isinstance(schedule, str):
        schedule = parse_cron(schedule)
    elif not isinstance(schedule, CronSchedule):
        raise TypeError(f"schedule must be CronSchedule or str, got {type(schedule).__name__}")
    _validate_interval(start, end)
    return list(_iter_firings(schedule, start, end))


def _group_windows(moments: list[datetime]) -> tuple[OverlapWindow, ...]:
    windows: list[OverlapWindow] = []
    for moment in moments:
        if windows and windows[-1].end == moment:
            windows[-1] = OverlapWindow(windows[-1].start, moment + _MINUTE)
        else:
            windows.append(OverlapWindow(moment, moment + _MINUTE))
    return tuple(windows)


def compare_schedules(
    schedule_a: CronSchedule | str,
    schedule_b: CronSchedule | str,
    start: datetime,
    end: datetime,
) -> CronWindowReport:
    """Count firings of both schedules in ``[start, end)`` and find shared windows."""
    times_a = firings(schedule_a, start, end)
    times_b = firings(schedule_b, start, end)
    shared = sorted(set(times_a).intersection(times_b))
    return CronWindowReport(
        start=start,
        end=end,
        count_a=len(times_a),
        count_b=len(times_b),
        overlap_count=len(shared),
        windows=_group_windows(shared),
    )
