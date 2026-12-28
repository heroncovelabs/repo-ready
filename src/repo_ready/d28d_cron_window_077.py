"""Cron firing counts and overlap windows (variant d28d-077).

Parses two standard 5-field cron expressions (minute, hour, day-of-month,
month, day-of-week) and evaluates them over a bounded, half-open UTC
interval ``[start, end)`` at minute resolution.  Reports how often each
schedule fires and the windows of consecutive minutes where both fire.

Supported field syntax: ``*``, ``N``, ``A-B``, any of those with ``/STEP``,
and comma-separated lists.  Day-of-week accepts ``0-7`` (both ``0`` and
``7`` mean Sunday).  When both day-of-month and day-of-week are restricted
a day matches if either matches, following classic cron semantics.

Stdlib only.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

__all__ = [
    "MAX_INTERVAL",
    "CronSchedule",
    "CronWindowError",
    "CronWindowReport",
    "OverlapWindow",
    "compare_schedules",
    "firing_times",
    "matches",
    "parse_cron",
]

MAX_INTERVAL = timedelta(days=366)
_MINUTE = timedelta(minutes=1)

# (name, low, high) for each of the five fields, in expression order.
_FIELDS: tuple[tuple[str, int, int], ...] = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day-of-month", 1, 31),
    ("month", 1, 12),
    ("day-of-week", 0, 7),
)


class CronWindowError(ValueError):
    """Raised for malformed cron expressions or invalid intervals."""


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; each field holds the allowed values."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool


@dataclass(frozen=True)
class OverlapWindow:
    """A half-open run ``[start, end)`` of minutes where both schedules fire."""

    start: datetime
    end: datetime

    @property
    def minutes(self) -> int:
        return (self.end - self.start) // _MINUTE


@dataclass(frozen=True)
class CronWindowReport:
    """Firing counts for two schedules and their shared firing windows."""

    start: datetime
    end: datetime
    count_a: int
    count_b: int
    overlap_count: int
    windows: tuple[OverlapWindow, ...]


def _parse_int(text: str, name: str) -> int:
    if not text.isdigit() or not text.isascii():
        raise CronWindowError(f"{name}: expected a non-negative integer, got {text!r}")
    return int(text)


def _parse_field(text: str, name: str, low: int, high: int) -> tuple[frozenset[int], bool]:
    """Return the allowed values for one field and whether it is restricted."""
    values: set[int] = set()
    for part in text.split(","):
        if not part:
            raise CronWindowError(f"{name}: empty list element in {text!r}")
        base, sep, step_text = part.partition("/")
        step = 1
        if sep:
            step = _parse_int(step_text, name)
            if step < 1:
                raise CronWindowError(f"{name}: step must be >= 1, got {step}")
        if base == "*":
            first, last = low, high
        elif "-" in base:
            first_text, _, last_text = base.partition("-")
            first = _parse_int(first_text, name)
            last = _parse_int(last_text, name)
            if first > last:
                raise CronWindowError(f"{name}: descending range {base!r}")
        else:
            first = _parse_int(base, name)
            last = high if sep else first
        for value in (first, last):
            if not low <= value <= high:
                raise CronWindowError(f"{name}: {value} outside {low}-{high}")
        values.update(range(first, last + 1, step))
    # Like Vixie cron, a field starting with "*" (including "*/N") is unrestricted.
    return frozenset(values), not text.startswith("*")


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression into a :class:`CronSchedule`."""
    if not isinstance(expression, str):
        raise CronWindowError(f"expression must be a str, got {type(expression).__name__}")
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise CronWindowError(f"expected 5 fields, got {len(parts)} in {expression!r}")
    parsed = [
        _parse_field(part, name, low, high)
        for part, (name, low, high) in zip(parts, _FIELDS)
    ]
    (minutes, _), (hours, _), (dom, dom_restricted), (months, _), (dow, dow_restricted) = parsed
    if 7 in dow:
        dow = (dow - {7}) | {0}
    return CronSchedule(
        expression=" ".join(parts),
        minutes=minutes,
        hours=hours,
        days_of_month=dom,
        months=months,
        days_of_week=dow,
        dom_restricted=dom_restricted,
        dow_restricted=dow_restricted,
    )


def _day_matches(schedule: CronSchedule, day: date) -> bool:
    if day.month not in schedule.months:
        return False
    dom_ok = day.day in schedule.days_of_month
    dow_ok = (day.weekday() + 1) % 7 in schedule.days_of_week
    if schedule.dom_restricted and schedule.dow_restricted:
        return dom_ok or dow_ok
    return dom_ok and dow_ok


def matches(schedule: CronSchedule, moment: datetime) -> bool:
    """Return True if ``schedule`` fires at the (UTC) minute of ``moment``."""
    moment = _as_utc(moment, "moment")
    return (
        moment.second == 0
        and moment.microsecond == 0
        and moment.minute in schedule.minutes
        and moment.hour in schedule.hours
        and _day_matches(schedule, moment.date())
    )


def _as_utc(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise CronWindowError(f"{name} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise CronWindowError(f"{name} must be timezone-aware (UTC)")
    if offset:
        raise CronWindowError(f"{name} must be in UTC, got offset {offset}")
    return value.astimezone(timezone.utc)


def _validate_interval(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    start = _as_utc(start, "start")
    end = _as_utc(end, "end")
    if end < start:
        raise CronWindowError("end must not be before start")
    if end - start > MAX_INTERVAL:
        raise CronWindowError(f"interval exceeds maximum of {MAX_INTERVAL.days} days")
    return start, end


def _firing_times(schedule: CronSchedule, start: datetime, end: datetime) -> list[datetime]:
    hours = sorted(schedule.hours)
    minutes = sorted(schedule.minutes)
    times: list[datetime] = []
    day = start.date()
    while day <= end.date():
        if _day_matches(schedule, day):
            for hour in hours:
                for minute in minutes:
                    moment = datetime(day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc)
                    if start <= moment < end:
                        times.append(moment)
        day += timedelta(days=1)
    return times


def firing_times(schedule: CronSchedule, start: datetime, end: datetime) -> list[datetime]:
    """Return the ascending UTC minutes in ``[start, end)`` where ``schedule`` fires."""
    start, end = _validate_interval(start, end)
    return _firing_times(schedule, start, end)


def _group_windows(times: list[datetime]) -> tuple[OverlapWindow, ...]:
    windows: list[OverlapWindow] = []
    for moment in times:
        if windows and windows[-1].end == moment:
            windows[-1] = OverlapWindow(windows[-1].start, moment + _MINUTE)
        else:
            windows.append(OverlapWindow(moment, moment + _MINUTE))
    return tuple(windows)


def compare_schedules(
    expression_a: str, expression_b: str, start: datetime, end: datetime
) -> CronWindowReport:
    """Count firings of two cron expressions in ``[start, end)`` and find overlaps.

    Overlap windows are maximal runs of consecutive minutes where both
    schedules fire, returned in ascending order.
    """
    schedule_a = parse_cron(expression_a)
    schedule_b = parse_cron(expression_b)
    start, end = _validate_interval(start, end)
    times_a = _firing_times(schedule_a, start, end)
    times_b = _firing_times(schedule_b, start, end)
    shared = sorted(set(times_a) & set(times_b))
    return CronWindowReport(
        start=start,
        end=end,
        count_a=len(times_a),
        count_b=len(times_b),
        overlap_count=len(shared),
        windows=_group_windows(shared),
    )
