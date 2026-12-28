"""Firing counts and overlap windows for two 5-field cron schedules (variant d28d-107).

Schedules use the classic ``minute hour day-of-month month day-of-week``
syntax: ``*``, single values, ``a-b`` ranges, ``/step`` suffixes and comma
lists. Day-of-week accepts 0-7 where both 0 and 7 mean Sunday. When both the
day-of-month and day-of-week fields are restricted, a day matches if either
field matches (Vixie cron semantics).

Intervals are half-open ``[start, end)`` in UTC, minute-aligned and bounded
by ``MAX_INTERVAL``. Everything is stdlib-only and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

MAX_INTERVAL = timedelta(days=366)

_ONE_MINUTE = timedelta(minutes=1)
_FIELD_NAMES = ("minute", "hour", "day-of-month", "month", "day-of-week")
_FIELD_BOUNDS = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))


@dataclass(frozen=True)
class CronSchedule:
    """A parsed 5-field cron expression."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, moment: datetime) -> bool:
        """Return True if the calendar day of ``moment`` is eligible."""
        if moment.month not in self.months:
            return False
        dom_ok = moment.day in self.days_of_month
        # Python: Monday == 0; cron: Sunday == 0.
        dow_ok = (moment.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


@dataclass(frozen=True)
class OverlapWindow:
    """A maximal run of consecutive minutes on which both schedules fire."""

    start: datetime
    end: datetime  # exclusive: one minute after the last shared firing
    firings: int


@dataclass(frozen=True)
class CronWindowReport:
    """Comparison of two schedules over ``[start, end)``."""

    start: datetime
    end: datetime
    count_a: int
    count_b: int
    shared_count: int
    windows: tuple[OverlapWindow, ...]


def _parse_int(text: str, name: str, low: int, high: int) -> int:
    if not (text.isascii() and text.isdigit()):
        raise ValueError(f"{name}: {text!r} is not a non-negative integer")
    value = int(text)
    if not low <= value <= high:
        raise ValueError(f"{name}: {value} is outside {low}-{high}")
    return value


def _parse_field(text: str, name: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for part in text.split(","):
        if not part:
            raise ValueError(f"{name}: empty list element in {text!r}")
        base, sep, step_text = part.partition("/")
        step = 1
        if sep:
            step = _parse_int(step_text, name, 1, high - low + 1)
        if base == "*":
            first, last = low, high
        elif "-" in base:
            first_text, _, last_text = base.partition("-")
            first = _parse_int(first_text, name, low, high)
            last = _parse_int(last_text, name, low, high)
            if first > last:
                raise ValueError(f"{name}: range {base!r} is reversed")
        else:
            first = _parse_int(base, name, low, high)
            last = high if sep else first
        values.update(range(first, last + 1, step))
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression, raising on any malformed input."""
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be str, got {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError(f"cron expression must have 5 fields, got {len(fields)}: {expression!r}")
    parsed = [
        _parse_field(text, name, low, high)
        for text, name, (low, high) in zip(fields, _FIELD_NAMES, _FIELD_BOUNDS)
    ]
    minutes, hours, days_of_month, months, days_of_week = parsed
    if 7 in days_of_week:
        days_of_week = (days_of_week - {7}) | {0}
    return CronSchedule(
        expression=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=days_of_week,
        # Like Vixie cron, a field starting with "*" (including "*/n") is unrestricted.
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _validate_moment(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be timezone-aware UTC")
    if value.second or value.microsecond:
        raise ValueError(f"{name} must be aligned to a whole minute")
    return value.astimezone(timezone.utc)


def _validate_interval(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    start = _validate_moment(start, "start")
    end = _validate_moment(end, "end")
    if end < start:
        raise ValueError("end must not be before start")
    if end - start > MAX_INTERVAL:
        raise ValueError(f"interval exceeds maximum of {MAX_INTERVAL.days} days")
    return start, end


def _as_schedule(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def fire_times(schedule: CronSchedule | str, start: datetime, end: datetime) -> list[datetime]:
    """Return every firing time in ``[start, end)`` in ascending order."""
    cron = _as_schedule(schedule)
    start, end = _validate_interval(start, end)
    times: list[datetime] = []
    day = start.replace(hour=0, minute=0)
    while day < end:
        if cron.matches_day(day):
            for hour in sorted(cron.hours):
                for minute in sorted(cron.minutes):
                    moment = day.replace(hour=hour, minute=minute)
                    if start <= moment < end:
                        times.append(moment)
        day += timedelta(days=1)
    return times


def count_firings(schedule: CronSchedule | str, start: datetime, end: datetime) -> int:
    """Return how many times ``schedule`` fires in ``[start, end)``."""
    return len(fire_times(schedule, start, end))


def _group_windows(shared: list[datetime]) -> tuple[OverlapWindow, ...]:
    windows: list[OverlapWindow] = []
    for moment in shared:
        if windows and windows[-1].end == moment:
            last = windows[-1]
            windows[-1] = OverlapWindow(last.start, moment + _ONE_MINUTE, last.firings + 1)
        else:
            windows.append(OverlapWindow(moment, moment + _ONE_MINUTE, 1))
    return tuple(windows)


def compare_schedules(
    schedule_a: CronSchedule | str,
    schedule_b: CronSchedule | str,
    start: datetime,
    end: datetime,
) -> CronWindowReport:
    """Count firings of both schedules and the windows where they coincide."""
    cron_a = _as_schedule(schedule_a)
    cron_b = _as_schedule(schedule_b)
    start, end = _validate_interval(start, end)
    times_a = fire_times(cron_a, start, end)
    times_b = fire_times(cron_b, start, end)
    shared = sorted(set(times_a).intersection(times_b))
    return CronWindowReport(
        start=start,
        end=end,
        count_a=len(times_a),
        count_b=len(times_b),
        shared_count=len(shared),
        windows=_group_windows(shared),
    )
