"""Evaluate standard 5-field cron expressions to next-fire UTC timestamps (variant d28b-199).

Supported field syntax: ``*``, single values, ranges ``a-b``, steps ``*/n``,
``a-b/n`` and ``a/n`` (``a`` through the field maximum), and comma lists of
those. Months accept ``JAN``-``DEC`` and days of week accept ``SUN``-``SAT``
(case-insensitive); day of week ``7`` is an alias for Sunday. When both day of
month and day of week are restricted, a day matches if either does (Vixie cron
semantics). All results are timezone-aware UTC datetimes with zero seconds.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = ["CronSchedule", "next_fire", "next_fires", "parse_cron"]

_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_DOW_NAMES = {name: index for index, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))}
# Largest day count each month can have (February in leap years).
_MAX_MONTH_DAYS = {month: calendar.monthrange(2000, month)[1] for month in range(1, 13)}


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    aliases: dict[str, int]


_MINUTE = _FieldSpec("minute", 0, 59, {})
_HOUR = _FieldSpec("hour", 0, 23, {})
_DAY_OF_MONTH = _FieldSpec("day-of-month", 1, 31, {})
_MONTH = _FieldSpec("month", 1, 12, _MONTH_NAMES)
_DAY_OF_WEEK = _FieldSpec("day-of-week", 0, 7, _DOW_NAMES)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; each field holds its allowed values in ascending order."""

    expression: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    day_of_month_restricted: bool
    day_of_week_restricted: bool

    def matches_day(self, moment: datetime) -> bool:
        """Return whether the calendar day of ``moment`` satisfies the day fields."""
        dom_ok = moment.day in self.days_of_month
        dow_ok = (moment.weekday() + 1) % 7 in self.days_of_week
        if self.day_of_month_restricted and self.day_of_week_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Return whether ``moment`` (to the minute) is a fire time of this schedule."""
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and moment.month in self.months
            and self.matches_day(moment)
        )


def _parse_value(token: str, spec: _FieldSpec) -> int:
    alias = spec.aliases.get(token.upper())
    if alias is not None:
        return alias
    if not token.isascii() or not token.isdigit():
        raise ValueError(f"invalid {spec.name} value {token!r}")
    value = int(token)
    if not spec.low <= value <= spec.high:
        raise ValueError(f"{spec.name} value {value} out of range {spec.low}-{spec.high}")
    return value


def _parse_field(text: str, spec: _FieldSpec) -> tuple[frozenset[int], bool]:
    """Parse one field; return its values and whether it restricts anything (not ``*``)."""
    values: set[int] = set()
    for part in text.split(","):
        if not part:
            raise ValueError(f"empty list item in {spec.name} field {text!r}")
        range_text, slash, step_text = part.partition("/")
        step = 1
        if slash:
            if not step_text.isascii() or not step_text.isdigit() or int(step_text) == 0:
                raise ValueError(f"invalid {spec.name} step {step_text!r}")
            step = int(step_text)
        if range_text == "*":
            low, high = spec.low, spec.high
        elif "-" in range_text:
            start_text, _, end_text = range_text.partition("-")
            low, high = _parse_value(start_text, spec), _parse_value(end_text, spec)
            if low > high:
                raise ValueError(f"descending {spec.name} range {range_text!r}")
        else:
            low = _parse_value(range_text, spec)
            high = spec.high if slash else low
        values.update(range(low, high + 1, step))
    return frozenset(values), text != "*"


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression (minute hour day-of-month month day-of-week).

    Raises ``TypeError`` for non-string input and ``ValueError`` for malformed
    expressions or ones that can never fire (e.g. ``0 0 30 2 *``).
    """
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be a str, not {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError(f"cron expression must have 5 fields, got {len(fields)}: {expression!r}")
    minutes, _ = _parse_field(fields[0], _MINUTE)
    hours, _ = _parse_field(fields[1], _HOUR)
    days_of_month, dom_restricted = _parse_field(fields[2], _DAY_OF_MONTH)
    months, _ = _parse_field(fields[3], _MONTH)
    days_of_week, dow_restricted = _parse_field(fields[4], _DAY_OF_WEEK)
    if 7 in days_of_week:
        days_of_week = (days_of_week - {7}) | {0}
    if dom_restricted and not dow_restricted:
        if not any(day <= _MAX_MONTH_DAYS[month] for month in months for day in days_of_month):
            raise ValueError(f"cron expression never fires: {expression!r}")
    return CronSchedule(
        expression=" ".join(fields),
        minutes=tuple(sorted(minutes)),
        hours=tuple(sorted(hours)),
        days_of_month=tuple(sorted(days_of_month)),
        months=tuple(sorted(months)),
        days_of_week=tuple(sorted(days_of_week)),
        day_of_month_restricted=dom_restricted,
        day_of_week_restricted=dow_restricted,
    )


def _to_utc(after: datetime) -> datetime:
    if not isinstance(after, datetime):
        raise TypeError(f"after must be a datetime, not {type(after).__name__}")
    if after.tzinfo is None or after.utcoffset() is None:
        raise ValueError("after must be timezone-aware")
    return after.astimezone(timezone.utc)


def _next_after(schedule: CronSchedule, after: datetime) -> datetime:
    moment = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    while True:
        if moment.month not in schedule.months:
            year, month = divmod(moment.year * 12 + moment.month, 12)
            moment = moment.replace(year=year, month=month + 1, day=1, hour=0, minute=0)
        elif not schedule.matches_day(moment):
            moment = moment.replace(hour=0, minute=0) + timedelta(days=1)
        elif moment.hour not in schedule.hours:
            moment = moment.replace(minute=0) + timedelta(hours=1)
        elif moment.minute not in schedule.minutes:
            moment += timedelta(minutes=1)
        else:
            return moment


def _as_schedule(cron: str | CronSchedule) -> CronSchedule:
    return cron if isinstance(cron, CronSchedule) else parse_cron(cron)


def next_fire(cron: str | CronSchedule, after: datetime) -> datetime:
    """Return the first fire time strictly after ``after``, as an aware UTC datetime."""
    return _next_after(_as_schedule(cron), _to_utc(after))


def next_fires(cron: str | CronSchedule, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` fire times strictly after ``after``, in ascending order."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be an int, not {type(count).__name__}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    schedule = _as_schedule(cron)
    moment = _to_utc(after)
    fires: list[datetime] = []
    for _ in range(count):
        moment = _next_after(schedule, moment)
        fires.append(moment)
    return fires
