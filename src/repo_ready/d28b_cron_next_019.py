"""Evaluate standard 5-field cron expressions to next-fire UTC timestamps.

Pure standard library.  :func:`parse_cron` turns an expression of the form
``minute hour day-of-month month day-of-week`` into a :class:`CronSchedule`,
and :func:`next_fire` / :func:`next_fires` compute the fire times strictly
after a given timezone-aware instant, always returned in UTC.

Each field accepts ``*``, single values, ``a-b`` ranges, ``/step`` suffixes
(``*/15``, ``1-30/5``, ``5/10`` meaning ``5-max/10``) and comma lists.  The
month field also accepts ``JAN``-``DEC`` and the day-of-week field ``SUN``-``SAT``
(case-insensitive); day-of-week ``7`` is an alias for Sunday (``0``).

As in Vixie cron, when both day-of-month and day-of-week are restricted (do
not start with ``*``) a day matches if *either* field matches; otherwise
both must match.

Malformed expressions raise :class:`ValueError`; wrong argument types raise
:class:`TypeError`.  Results depend only on the inputs, so they are
deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronSchedule",
    "next_fire",
    "next_fires",
    "parse_cron",
]

#: Days searched before a schedule is declared unsatisfiable.  Covers the
#: longest gap between leap days (eight years, e.g. 2096 to 2104).
MAX_SEARCH_DAYS = 366 * 9

_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN",
         "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_WEEKDAY_NAMES = {
    name: index
    for index, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}

_NUMBER = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    aliases: dict[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day-of-month", 1, 31, {}),
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    _FieldSpec("day-of-week", 0, 7, _WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; every field is a sorted tuple of values."""

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: datetime) -> bool:
        """Return whether the calendar date of ``day`` is a firing day."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


def _parse_value(token: str, spec: _FieldSpec) -> int:
    alias = spec.aliases.get(token.upper())
    if alias is not None:
        return alias
    if not _NUMBER.fullmatch(token):
        raise ValueError(f"invalid {spec.name} value: {token!r}")
    value = int(token)
    if not spec.low <= value <= spec.high:
        raise ValueError(
            f"{spec.name} value {value} out of range {spec.low}-{spec.high}"
        )
    return value


def _parse_item(item: str, spec: _FieldSpec) -> set[int]:
    base, sep, step_text = item.partition("/")
    step = 1
    if sep:
        if not _NUMBER.fullmatch(step_text) or int(step_text) == 0:
            raise ValueError(f"invalid {spec.name} step: {item!r}")
        step = int(step_text)

    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        low = _parse_value(start_text, spec)
        high = _parse_value(end_text, spec)
        if low > high:
            raise ValueError(f"invalid {spec.name} range: {item!r}")
    else:
        low = _parse_value(base, spec)
        high = spec.high if sep else low
    return set(range(low, high + 1, step))


def _parse_field(text: str, spec: _FieldSpec) -> tuple[int, ...]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise ValueError(f"empty item in {spec.name} field: {text!r}")
        values |= _parse_item(item, spec)
    if spec.name == "day-of-week" and 7 in values:
        values.discard(7)
        values.add(0)
    return tuple(sorted(values))


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression into a :class:`CronSchedule`."""
    if not isinstance(expression, str):
        raise TypeError(
            f"cron expression must be a str, not {type(expression).__name__}"
        )
    fields = expression.split()
    if not fields:
        raise ValueError("cron expression is empty")
    if len(fields) != len(_FIELDS):
        raise ValueError(
            f"cron expression must have {len(_FIELDS)} fields, got {len(fields)}"
        )
    minutes, hours, days, months, weekdays = (
        _parse_field(text, spec) for text, spec in zip(fields, _FIELDS)
    )
    return CronSchedule(
        minutes=minutes,
        hours=hours,
        days_of_month=days,
        months=months,
        days_of_week=weekdays,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _as_schedule(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def next_fire(schedule: CronSchedule | str, after: datetime) -> datetime:
    """Return the first fire time strictly after ``after``, in UTC.

    ``after`` must be a timezone-aware :class:`datetime`; seconds and
    microseconds are ignored except that the result is always later.
    """
    cron = _as_schedule(schedule)
    if not isinstance(after, datetime):
        raise TypeError(f"after must be a datetime, not {type(after).__name__}")
    if after.tzinfo is None or after.utcoffset() is None:
        raise ValueError("after must be timezone-aware")

    start = after.astimezone(timezone.utc).replace(second=0, microsecond=0)
    start += timedelta(minutes=1)
    day = start.replace(hour=0, minute=0)
    for _ in range(MAX_SEARCH_DAYS):
        if cron.matches_day(day):
            for hour in cron.hours:
                for minute in cron.minutes:
                    candidate = day.replace(hour=hour, minute=minute)
                    if candidate >= start:
                        return candidate
        day += timedelta(days=1)
    raise ValueError("cron expression never fires")


def next_fires(
    schedule: CronSchedule | str, after: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` fire times after ``after``, ascending, in UTC."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be an int, not {type(count).__name__}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    cron = _as_schedule(schedule)
    fires: list[datetime] = []
    current = after
    for _ in range(count):
        current = next_fire(cron, current)
        fires.append(current)
    return fires
