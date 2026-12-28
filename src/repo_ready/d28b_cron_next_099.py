"""Compute deterministic next-fire UTC timestamps for 5-field cron expressions.

Pure standard library.  :func:`parse_cron` turns an expression of the form
``minute hour day-of-month month day-of-week`` into a :class:`CronSchedule`;
:func:`next_fire` and :func:`next_fires` return the fire times strictly after
an injected, timezone-aware ``after`` moment, always as UTC datetimes.

Each field accepts ``*``, single values, ranges ``a-b``, steps ``*/n``,
``a-b/n`` and ``a/n`` (from ``a`` to the field maximum), and comma-separated
lists of those.  Months accept ``JAN``-``DEC`` and days of week ``SUN``-``SAT``
(case-insensitive); day of week ``7`` is an alias for Sunday (``0``).

As in Vixie cron, when both day of month and day of week are restricted
(neither starts with ``*``) a day matches if *either* field matches.
Expressions that can never fire, such as ``0 0 30 2 *``, are rejected.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

__all__ = [
    "CronSchedule",
    "next_fire",
    "next_fires",
    "parse_cron",
]

_MONTH_NAMES = {
    name: number
    for number, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_WEEKDAY_NAMES = {name: number for number, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))}

#: Longest possible length of each month, counting February in leap years.
_MAX_MONTH_DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

#: Any satisfiable schedule fires within 8 years (Feb 29 can skip 2100).
_SEARCH_DAYS = 366 * 9

_NUMBER = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    aliases: Mapping[str, int]


_MINUTE = _FieldSpec("minute", 0, 59, {})
_HOUR = _FieldSpec("hour", 0, 23, {})
_DAY_OF_MONTH = _FieldSpec("day-of-month", 1, 31, {})
_MONTH = _FieldSpec("month", 1, 12, _MONTH_NAMES)
_DAY_OF_WEEK = _FieldSpec("day-of-week", 0, 7, _WEEKDAY_NAMES)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; each field is a sorted tuple of allowed values.

    ``days_of_week`` uses ``0`` for Sunday through ``6`` for Saturday.
    """

    expression: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    day_of_month_restricted: bool
    day_of_week_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return whether the schedule fires at some time on ``day``."""
        if day.month not in self.months:
            return False
        dom_match = day.day in self.days_of_month
        dow_match = (day.weekday() + 1) % 7 in self.days_of_week
        if self.day_of_month_restricted and self.day_of_week_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        """Return whether the schedule fires at the UTC minute of ``moment``."""
        moment = _to_utc(moment)
        return moment.minute in self.minutes and moment.hour in self.hours and self.matches_day(moment.date())


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression, raising ``ValueError`` if it is malformed."""
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be a str, got {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError(f"cron expression must have 5 fields, got {len(fields)}: {expression!r}")
    minute, hour, day_of_month, month, day_of_week = fields
    days_of_week = tuple(sorted({value % 7 for value in _parse_field(day_of_week, _DAY_OF_WEEK)}))
    schedule = CronSchedule(
        expression=" ".join(fields),
        minutes=_parse_field(minute, _MINUTE),
        hours=_parse_field(hour, _HOUR),
        days_of_month=_parse_field(day_of_month, _DAY_OF_MONTH),
        months=_parse_field(month, _MONTH),
        days_of_week=days_of_week,
        day_of_month_restricted=not day_of_month.startswith("*"),
        day_of_week_restricted=not day_of_week.startswith("*"),
    )
    if not schedule.day_of_week_restricted and not any(
        schedule.days_of_month[0] <= _MAX_MONTH_DAYS[m - 1] for m in schedule.months
    ):
        raise ValueError(f"cron expression can never fire: {expression!r}")
    return schedule


def next_fire(schedule: CronSchedule | str, after: datetime) -> datetime:
    """Return the first fire time strictly after ``after``, as a UTC datetime.

    ``after`` must be timezone-aware; seconds and microseconds are ignored
    when picking the next whole minute.
    """
    cron = _coerce_schedule(schedule)
    start = _to_utc(after).replace(second=0, microsecond=0)
    try:
        start += timedelta(minutes=1)
        day = start.date()
        for offset in range(_SEARCH_DAYS):
            if cron.matches_day(day):
                found = _first_time_on_day(cron, day, start if offset == 0 else None)
                if found is not None:
                    return found
            day += timedelta(days=1)
    except OverflowError:
        pass
    raise ValueError(f"no fire time after {after.isoformat()} for {cron.expression!r}")


def next_fires(schedule: CronSchedule | str, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` fire times strictly after ``after``, ascending."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be an int, got {type(count).__name__}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    cron = _coerce_schedule(schedule)
    fires: list[datetime] = []
    moment = after
    for _ in range(count):
        moment = next_fire(cron, moment)
        fires.append(moment)
    return fires


def _parse_field(text: str, spec: _FieldSpec) -> tuple[int, ...]:
    values: set[int] = set()
    for part in text.split(","):
        if not part:
            raise ValueError(f"empty list item in {spec.name} field: {text!r}")
        base, slash, step_text = part.partition("/")
        step = _parse_number(step_text, spec, allow_names=False) if slash else 1
        if step < 1:
            raise ValueError(f"step must be at least 1 in {spec.name} field: {part!r}")
        if base == "*":
            low, high = spec.low, spec.high
        elif "-" in base:
            low_text, _, high_text = base.partition("-")
            low = _parse_value(low_text, spec)
            high = _parse_value(high_text, spec)
            if low > high:
                raise ValueError(f"descending range in {spec.name} field: {part!r}")
        else:
            low = _parse_value(base, spec)
            high = spec.high if slash else low
        values.update(range(low, high + 1, step))
    return tuple(sorted(values))


def _parse_value(text: str, spec: _FieldSpec) -> int:
    value = _parse_number(text, spec, allow_names=True)
    if not spec.low <= value <= spec.high:
        raise ValueError(f"{spec.name} value {value} outside {spec.low}-{spec.high}")
    return value


def _parse_number(text: str, spec: _FieldSpec, *, allow_names: bool) -> int:
    if allow_names and text.upper() in spec.aliases:
        return spec.aliases[text.upper()]
    if not _NUMBER.fullmatch(text):
        raise ValueError(f"invalid {spec.name} token: {text!r}")
    return int(text)


def _coerce_schedule(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def _to_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError(f"expected a datetime, got {type(moment).__name__}")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return moment.astimezone(UTC)


def _first_time_on_day(cron: CronSchedule, day: date, start: datetime | None) -> datetime | None:
    for hour in cron.hours:
        if start is not None and hour < start.hour:
            continue
        for minute in cron.minutes:
            if start is not None and hour == start.hour and minute < start.minute:
                continue
            return datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC)
    return None
