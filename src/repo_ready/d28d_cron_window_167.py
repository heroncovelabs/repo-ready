"""Firing counts and overlap windows for two 5-field cron schedules.

Pure standard library (variant d28d-167).

A schedule is a standard 5-field cron expression::

    minute hour day-of-month month day-of-week

Each field accepts ``*``, a value, ``a-b`` ranges, ``*/n`` or ``a-b/n`` steps
and comma-separated lists of those.  Ranges are minute 0-59, hour 0-23,
day-of-month 1-31, month 1-12 and day-of-week 0-7 (0 and 7 are both Sunday).
Day-of-month and day-of-week follow the classic cron rule: when either field
starts with ``*`` both must match, otherwise a day matches if either does.

All times are instants.  Naive datetimes are rejected; aware datetimes are
converted to UTC.  Intervals are half-open ``[start, end)`` and may span at
most :data:`MAX_WINDOW_DAYS` days.

Public API:

- :func:`parse_cron` -> :class:`CronSchedule`
- :func:`firing_times` / :func:`count_firings` over an interval
- :func:`overlap_windows`: the merged UTC intervals during which a job of
  ``duration_minutes`` started by one schedule runs at the same time as a job
  started by the other schedule.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

__all__ = [
    "MAX_DURATION_MINUTES",
    "MAX_WINDOW_DAYS",
    "CronSchedule",
    "OverlapWindow",
    "count_firings",
    "firing_times",
    "overlap_windows",
    "parse_cron",
]

MAX_WINDOW_DAYS = 366
MAX_DURATION_MINUTES = 1440

_UTC = timezone.utc
_DIGITS = "0123456789"
_MAX_FIELD_DIGITS = 3  # every bound is at most 3 digits; longer input is malformed

# (field name, low, high) for minute, hour, day-of-month, month, day-of-week.
_FIELD_SPECS: tuple[tuple[str, int, int], ...] = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day-of-month", 1, 31),
    ("month", 1, 12),
    ("day-of-week", 0, 7),
)


def _check_int_set(name: str, value: object, low: int, high: int) -> None:
    if not isinstance(value, frozenset):
        raise TypeError(f"{name} must be a frozenset of ints, got {type(value).__name__}")
    for item in value:
        if type(item) is not int or not low <= item <= high:
            raise ValueError(f"{name} holds {item!r}, expected an int in {low}-{high}")
    if not value:
        raise ValueError(f"{name} must not be empty")


@dataclass(frozen=True)
class CronSchedule:
    """A parsed 5-field cron schedule.  Use :func:`parse_cron` to build one."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_star: bool = False
    dow_star: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.expression, str):
            raise TypeError("expression must be a str")
        _check_int_set("minutes", self.minutes, 0, 59)
        _check_int_set("hours", self.hours, 0, 23)
        _check_int_set("days_of_month", self.days_of_month, 1, 31)
        _check_int_set("months", self.months, 1, 12)
        _check_int_set("days_of_week", self.days_of_week, 0, 6)
        if type(self.dom_star) is not bool or type(self.dow_star) is not bool:
            raise TypeError("dom_star and dow_star must be bool")

    def matches_date(self, day: date) -> bool:
        """Return True when a job of this schedule fires on ``day`` at some time."""
        if not isinstance(day, date) or isinstance(day, datetime):
            raise TypeError("day must be a datetime.date")
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        # Python: Monday=0 .. Sunday=6; cron: Sunday=0 .. Saturday=6.
        dow_ok = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_star or self.dow_star:
            return dom_ok and dow_ok
        return dom_ok or dow_ok


@dataclass(frozen=True)
class OverlapWindow:
    """A half-open UTC interval ``[start, end)`` during which two jobs overlap."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        for name, value in (("start", self.start), ("end", self.end)):
            if not isinstance(value, datetime):
                raise TypeError(f"{name} must be a datetime")
            if value.utcoffset() is None:
                raise ValueError(f"{name} must be timezone-aware")
        if self.start.utcoffset() != timedelta(0) or self.end.utcoffset() != timedelta(0):
            raise ValueError("OverlapWindow times must be in UTC")
        if self.start >= self.end:
            raise ValueError("OverlapWindow start must be before end")

    @property
    def minutes(self) -> int:
        """Length of the window in whole minutes."""
        return int((self.end - self.start).total_seconds() // 60)


def _parse_number(text: str, field_name: str, expression: str) -> int:
    if not text or len(text) > _MAX_FIELD_DIGITS or any(c not in _DIGITS for c in text):
        raise ValueError(f"invalid {field_name} value {text!r} in cron {expression!r}")
    return int(text)


def _parse_field(
    text: str, field_name: str, low: int, high: int, expression: str
) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise ValueError(f"empty {field_name} list item in cron {expression!r}")
        base, has_step, step_text = item.partition("/")
        step = 1
        if has_step:
            step = _parse_number(step_text, field_name, expression)
            if step < 1:
                raise ValueError(f"{field_name} step must be at least 1 in cron {expression!r}")
        if base == "*":
            first, last = low, high
        elif "-" in base:
            left, _, right = base.partition("-")
            first = _parse_number(left, field_name, expression)
            last = _parse_number(right, field_name, expression)
            if first > last:
                raise ValueError(f"{field_name} range {base!r} is reversed in cron {expression!r}")
        else:
            first = _parse_number(base, field_name, expression)
            last = high if has_step else first
        if first < low or last > high:
            raise ValueError(
                f"{field_name} value out of range {low}-{high} in cron {expression!r}"
            )
        values.update(range(first, last + 1, step))
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression.

    Raises ``TypeError`` for a non-str argument and ``ValueError`` for an empty,
    malformed or out-of-range expression.
    """
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be a str, got {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError(f"cron expression needs 5 fields, got {len(fields)}: {expression!r}")
    parsed: list[frozenset[int]] = []
    for text, (name, low, high) in zip(fields, _FIELD_SPECS):
        values = _parse_field(text, name, low, high, expression)
        if name == "day-of-week":
            # 7 is an alternate spelling of Sunday (0).
            values = frozenset(0 if v == 7 else v for v in values)
        parsed.append(values)
    minute, hour, dom, month, dow = parsed
    return CronSchedule(
        expression=expression,
        minutes=minute,
        hours=hour,
        days_of_month=dom,
        months=month,
        days_of_week=dow,
        dom_star=fields[2].startswith("*"),
        dow_star=fields[4].startswith("*"),
    )


def _as_schedule(value: object, label: str) -> CronSchedule:
    if isinstance(value, CronSchedule):
        return value
    if isinstance(value, str):
        return parse_cron(value)
    raise TypeError(f"{label} must be a cron str or CronSchedule, got {type(value).__name__}")


def _as_utc(value: object, label: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{label} must be a datetime, got {type(value).__name__}")
    if value.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware")
    return value.astimezone(_UTC)


def _check_interval(start: object, end: object) -> tuple[datetime, datetime]:
    start_utc = _as_utc(start, "start")
    end_utc = _as_utc(end, "end")
    if start_utc >= end_utc:
        raise ValueError("start must be before end")
    if end_utc - start_utc > timedelta(days=MAX_WINDOW_DAYS):
        raise ValueError(f"interval must not exceed {MAX_WINDOW_DAYS} days")
    return start_utc, end_utc


def firing_times(schedule: str | CronSchedule, start: datetime, end: datetime) -> tuple[datetime, ...]:
    """Return every UTC firing instant of ``schedule`` in ``[start, end)``, ascending."""
    sched = _as_schedule(schedule, "schedule")
    start_utc, end_utc = _check_interval(start, end)
    hours = sorted(sched.hours)
    minutes = sorted(sched.minutes)
    result: list[datetime] = []
    day = start_utc.date()
    last_day = end_utc.date()
    while day <= last_day:
        if sched.matches_date(day):
            for hour in hours:
                for minute in minutes:
                    instant = datetime(
                        day.year, day.month, day.day, hour, minute, tzinfo=_UTC
                    )
                    if start_utc <= instant < end_utc:
                        result.append(instant)
        day += timedelta(days=1)
    return tuple(result)


def count_firings(schedule: str | CronSchedule, start: datetime, end: datetime) -> int:
    """Return how many times ``schedule`` fires in ``[start, end)``."""
    return len(firing_times(schedule, start, end))


def _occupancy(
    instants: Sequence[datetime], duration: timedelta
) -> list[tuple[datetime, datetime]]:
    """Merge the ``[t, t + duration)`` intervals of ascending firing instants."""
    merged: list[tuple[datetime, datetime]] = []
    for instant in instants:
        finish = instant + duration
        if merged and instant <= merged[-1][1]:
            if finish > merged[-1][1]:
                merged[-1] = (merged[-1][0], finish)
        else:
            merged.append((instant, finish))
    return merged


def overlap_windows(
    first: str | CronSchedule,
    second: str | CronSchedule,
    start: datetime,
    end: datetime,
    duration_minutes: int = 1,
) -> tuple[OverlapWindow, ...]:
    """Return the merged UTC windows where jobs from both schedules run together.

    Each firing of ``first`` or ``second`` in ``[start, end)`` runs for
    ``duration_minutes``.  The result is the ascending, non-overlapping
    intersection of the two busy sets.  Runs that start inside the interval may
    end after ``end``.
    """
    sched_a = _as_schedule(first, "first")
    sched_b = _as_schedule(second, "second")
    start_utc, end_utc = _check_interval(start, end)
    if type(duration_minutes) is not int:
        raise TypeError(f"duration_minutes must be an int, got {type(duration_minutes).__name__}")
    if not 1 <= duration_minutes <= MAX_DURATION_MINUTES:
        raise ValueError(f"duration_minutes must be in 1-{MAX_DURATION_MINUTES}")
    duration = timedelta(minutes=duration_minutes)
    busy_a = _occupancy(firing_times(sched_a, start_utc, end_utc), duration)
    busy_b = _occupancy(firing_times(sched_b, start_utc, end_utc), duration)

    windows: list[OverlapWindow] = []
    i = j = 0
    while i < len(busy_a) and j < len(busy_b):
        a_start, a_end = busy_a[i]
        b_start, b_end = busy_b[j]
        lo = max(a_start, b_start)
        hi = min(a_end, b_end)
        if lo < hi:
            windows.append(OverlapWindow(start=lo, end=hi))
        if a_end <= b_end:
            i += 1
        else:
            j += 1
    return tuple(windows)
