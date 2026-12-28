"""Evaluate standard 5-field cron expressions to find next-fire UTC timestamps.

An expression has five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a number,
a range ``a-b``, or any of those followed by a step ``/n``; ``a/n`` means
``a-max/n``.  Months accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT``
(case-insensitive) wherever a number is allowed.

As in Vixie cron, when both day-of-month and day-of-week are restricted (do
not start with ``*``) a day matches if *either* field matches; otherwise both
must match.

``parse_cron`` validates strictly and raises ``ValueError`` for malformed
expressions and ``TypeError`` for wrong argument types.  ``next_fire`` returns
the first matching minute strictly after a timezone-aware instant, always in
UTC, so identical input always yields identical output.  Only the standard
library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

__all__ = [
    "CronSchedule",
    "next_fire",
    "next_fires",
    "parse_cron",
]

_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_WEEKDAY_NAMES = {
    name: index for index, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}
# Longest possible day of each month, used to reject schedules that can never fire.
_MAX_MONTH_DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
# Any satisfiable schedule fires within this many days (Feb 29 can be 8 years apart).
_SEARCH_DAYS = 366 * 9

_NUMBER_RE = re.compile(r"[0-9]+")
_ITEM_RE = re.compile(r"(?P<base>\*|[0-9A-Za-z]+(?:-[0-9A-Za-z]+)?)(?:/(?P<step>[0-9]+))?")


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; every value tuple is sorted and de-duplicated."""

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days: tuple[int, ...]
    months: tuple[int, ...]
    weekdays: tuple[int, ...]
    day_restricted: bool
    weekday_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return whether ``day`` satisfies the month, day and weekday fields."""
        if day.month not in self.months:
            return False
        day_ok = day.day in self.days
        weekday_ok = (day.weekday() + 1) % 7 in self.weekdays
        if self.day_restricted and self.weekday_restricted:
            return day_ok or weekday_ok
        return day_ok and weekday_ok


def _parse_value(token: str, field: str, low: int, high: int, names: dict[str, int]) -> int:
    if _NUMBER_RE.fullmatch(token):
        value = int(token)
    elif token.upper() in names:
        value = names[token.upper()]
    else:
        raise ValueError(f"invalid {field} value {token!r}")
    if not low <= value <= high:
        raise ValueError(f"{field} value {value} is outside {low}-{high}")
    return value


def _parse_field(
    text: str, field: str, low: int, high: int, names: dict[str, int] | None = None
) -> frozenset[int]:
    names = names or {}
    values: set[int] = set()
    for item in text.split(","):
        match = _ITEM_RE.fullmatch(item)
        if match is None:
            raise ValueError(f"malformed {field} item {item!r}")
        base, step_text = match.group("base"), match.group("step")
        if base == "*":
            start, stop = low, high
        elif "-" in base:
            first, last = base.split("-")
            start = _parse_value(first, field, low, high, names)
            stop = _parse_value(last, field, low, high, names)
            if start > stop:
                raise ValueError(f"{field} range {item!r} is reversed")
        else:
            start = _parse_value(base, field, low, high, names)
            stop = high if step_text is not None else start
        step = 1
        if step_text is not None:
            step = int(step_text)
            if step < 1:
                raise ValueError(f"{field} step in {item!r} must be at least 1")
        values.update(range(start, stop + 1, step))
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron ``expression`` into a :class:`CronSchedule`."""
    if not isinstance(expression, str):
        raise TypeError("cron expression must be a string")
    fields = expression.split()
    if not fields:
        raise ValueError("cron expression is empty")
    if len(fields) != 5:
        raise ValueError(f"cron expression must have 5 fields, got {len(fields)}")
    minute, hour, day, month, weekday = fields
    weekdays = _parse_field(weekday, "day-of-week", 0, 7, _WEEKDAY_NAMES)
    if 7 in weekdays:
        weekdays = (weekdays - {7}) | {0}
    schedule = CronSchedule(
        minutes=tuple(sorted(_parse_field(minute, "minute", 0, 59))),
        hours=tuple(sorted(_parse_field(hour, "hour", 0, 23))),
        days=tuple(sorted(_parse_field(day, "day-of-month", 1, 31))),
        months=tuple(sorted(_parse_field(month, "month", 1, 12, _MONTH_NAMES))),
        weekdays=tuple(sorted(weekdays)),
        day_restricted=not day.startswith("*"),
        weekday_restricted=not weekday.startswith("*"),
    )
    if not schedule.weekday_restricted or not schedule.day_restricted:
        longest = max(_MAX_MONTH_DAYS[month_ - 1] for month_ in schedule.months)
        if schedule.days[0] > longest:
            raise ValueError(f"cron expression {expression!r} can never fire")
    return schedule


def _coerce_schedule(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def _start_minute(after: datetime) -> datetime:
    if not isinstance(after, datetime):
        raise TypeError("after must be a datetime")
    if after.tzinfo is None or after.utcoffset() is None:
        raise ValueError("after must be timezone-aware")
    utc = after.astimezone(timezone.utc).replace(second=0, microsecond=0)
    try:
        return utc + timedelta(minutes=1)
    except OverflowError:
        raise ValueError("no fire time exists after the maximum datetime") from None


def _first_fire(schedule: CronSchedule, start: datetime) -> datetime:
    """Return the first fire time at or after the minute-aligned UTC ``start``."""
    day = start.date()
    for _ in range(_SEARCH_DAYS):
        if schedule.matches_day(day):
            for hour in schedule.hours:
                for minute in schedule.minutes:
                    candidate = datetime.combine(day, time(hour, minute), timezone.utc)
                    if candidate >= start:
                        return candidate
        if day == date.max:
            break
        day += timedelta(days=1)
    raise ValueError("cron expression has no fire time in the supported date range")


def next_fire(schedule: CronSchedule | str, after: datetime) -> datetime:
    """Return the first UTC fire time strictly after the aware datetime ``after``."""
    return _first_fire(_coerce_schedule(schedule), _start_minute(after))


def next_fires(schedule: CronSchedule | str, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` UTC fire times after ``after``, in ascending order."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an integer")
    if count < 0:
        raise ValueError("count must not be negative")
    parsed = _coerce_schedule(schedule)
    fires: list[datetime] = []
    current = after
    for _ in range(count):
        current = next_fire(parsed, current)
        fires.append(current)
    return fires
