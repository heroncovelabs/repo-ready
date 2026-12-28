"""Evaluate standard 5-field cron expressions to deterministic UTC fire times.

Pure standard library.  :func:`parse_cron` turns an expression of the form
``minute hour day-of-month month day-of-week`` into a :class:`CronSchedule`.
Each field accepts:

- ``*`` for every value;
- a single value, such as ``5``;
- a range ``a-b`` (inclusive, ``a <= b``);
- a step ``*/s``, ``a-b/s`` or ``a/s`` (from ``a`` up to the field maximum);
- a comma separated list of the above, such as ``1,15,30-40/5``.

Months accept ``JAN``-``DEC`` and days of week ``SUN``-``SAT`` (case
insensitive).  Day of week runs from ``0`` (Sunday) to ``6``; ``7`` is an
alias for Sunday.  As in Vixie cron, when both day of month and day of week
are restricted (neither starts with ``*``) a day matches if *either* field
matches.

:func:`next_fire` and :func:`next_fires` return timezone-aware UTC datetimes
strictly after the injected ``after`` instant, so results never depend on the
wall clock.  Malformed input raises :class:`ValueError`; arguments of the
wrong type raise :class:`TypeError`.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime

__all__ = [
    "CronSchedule",
    "next_fire",
    "next_fires",
    "parse_cron",
]

_MONTH_NAMES = {name.upper(): index for index, name in enumerate(calendar.month_abbr) if name}
_DAY_NAMES = {"SUN": 0, "MON": 1, "TUE": 2, "WED": 3, "THU": 4, "FRI": 5, "SAT": 6}

# Days in each month of a leap year, used to reject dates that never occur.
_MAX_MONTH_DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

_NUMBER = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_MINUTE = _FieldSpec("minute", 0, 59, {})
_HOUR = _FieldSpec("hour", 0, 23, {})
_DAY_OF_MONTH = _FieldSpec("day-of-month", 1, 31, {})
_MONTH = _FieldSpec("month", 1, 12, _MONTH_NAMES)
_DAY_OF_WEEK = _FieldSpec("day-of-week", 0, 7, _DAY_NAMES)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; every field holds its sorted allowed values."""

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    day_of_month_restricted: bool
    day_of_week_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return whether ``day`` satisfies the month and day fields."""
        if day.month not in self.months:
            return False
        dom_match = day.day in self.days_of_month
        dow_match = (day.weekday() + 1) % 7 in self.days_of_week
        if self.day_of_month_restricted and self.day_of_week_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        """Return whether the minute containing ``moment`` (in UTC) fires."""
        moment = _to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression into a :class:`CronSchedule`."""
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be a string, got {type(expression).__name__}")
    fields = expression.split()
    if not fields:
        raise ValueError("cron expression is empty")
    if len(fields) != 5:
        raise ValueError(f"cron expression must have 5 fields, got {len(fields)}: {expression!r}")
    minute, hour, dom, month, dow = fields
    days_of_week = {0 if value == 7 else value for value in _parse_field(dow, _DAY_OF_WEEK)}
    schedule = CronSchedule(
        minutes=tuple(sorted(_parse_field(minute, _MINUTE))),
        hours=tuple(sorted(_parse_field(hour, _HOUR))),
        days_of_month=tuple(sorted(_parse_field(dom, _DAY_OF_MONTH))),
        months=tuple(sorted(_parse_field(month, _MONTH))),
        days_of_week=tuple(sorted(days_of_week)),
        day_of_month_restricted=not dom.startswith("*"),
        day_of_week_restricted=not dow.startswith("*"),
    )
    if not schedule.day_of_week_restricted and not any(
        day <= _MAX_MONTH_DAYS[month - 1]
        for month in schedule.months
        for day in schedule.days_of_month
    ):
        raise ValueError(f"cron expression never fires: {expression!r}")
    return schedule


def next_fire(schedule: CronSchedule | str, after: datetime) -> datetime:
    """Return the first UTC fire time strictly after ``after``."""
    return next_fires(schedule, after, 1)[0]


def next_fires(schedule: CronSchedule | str, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` UTC fire times strictly after ``after``, ascending."""
    if isinstance(schedule, str):
        schedule = parse_cron(schedule)
    elif not isinstance(schedule, CronSchedule):
        raise TypeError(f"schedule must be a CronSchedule or string, got {type(schedule).__name__}")
    if not isinstance(count, int) or isinstance(count, bool):
        raise TypeError(f"count must be an int, got {type(count).__name__}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    moment = _to_utc(after)
    fires: list[datetime] = []
    while len(fires) < count:
        moment = _next_after(schedule, moment)
        fires.append(moment)
    return fires


def _next_after(schedule: CronSchedule, after: datetime) -> datetime:
    start = after.replace(second=0, microsecond=0)
    for year in range(start.year, datetime.max.year + 1):
        for month in schedule.months:
            if (year, month) < (start.year, start.month):
                continue
            first_day = start.day if (year, month) == (start.year, start.month) else 1
            for day in range(first_day, calendar.monthrange(year, month)[1] + 1):
                if not schedule.matches_day(date(year, month, day)):
                    continue
                for hour in schedule.hours:
                    for minute in schedule.minutes:
                        candidate = datetime(year, month, day, hour, minute, tzinfo=UTC)
                        if candidate > start:
                            return candidate
    raise ValueError(f"no fire time after {after.isoformat()} within the supported date range")


def _to_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError(f"expected a datetime, got {type(moment).__name__}")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return moment.astimezone(UTC)


def _parse_field(text: str, spec: _FieldSpec) -> set[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise ValueError(f"empty list item in {spec.name} field {text!r}")
        values.update(_parse_item(item, spec))
    return values


def _parse_item(item: str, spec: _FieldSpec) -> range:
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not _NUMBER.fullmatch(step_text):
            raise ValueError(f"invalid step in {spec.name} field: {item!r}")
        step = int(step_text)
        if step < 1:
            raise ValueError(f"step must be at least 1 in {spec.name} field: {item!r}")
    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        low_text, _, high_text = base.partition("-")
        low, high = _parse_value(low_text, spec), _parse_value(high_text, spec)
        if low > high:
            raise ValueError(f"range start exceeds end in {spec.name} field: {item!r}")
    else:
        low = _parse_value(base, spec)
        high = spec.high if slash else low
    return range(low, high + 1, step)


def _parse_value(text: str, spec: _FieldSpec) -> int:
    named = spec.names.get(text.upper())
    if named is not None:
        return named
    if not _NUMBER.fullmatch(text):
        raise ValueError(f"invalid value {text!r} in {spec.name} field")
    value = int(text)
    if not spec.low <= value <= spec.high:
        raise ValueError(f"{spec.name} value {value} outside {spec.low}-{spec.high}")
    return value
