"""Deterministic next-fire times for standard 5-field cron expressions.

``parse_cron`` turns an expression such as ``"*/15 9-17 * * MON-FRI"`` into a
frozen ``CronSchedule``; ``next_fire`` returns the first matching minute
strictly after a timezone-aware instant and ``next_fires`` returns several in
ascending order.  All results are UTC ``datetime`` objects with seconds and
microseconds set to zero.

Supported field syntax: ``*``, single values, ranges ``a-b``, steps ``*/n``,
``a-b/n`` and ``a/n`` (from ``a`` to the field maximum), and comma-separated
lists of these.  Months accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT``
(case-insensitive); weekday ``7`` is an alias for Sunday.  As in Vixie cron,
when both day-of-month and day-of-week are restricted (do not start with
``*``) a day matches if either field matches.
"""

from __future__ import annotations

import re
from calendar import monthrange
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = ["CronError", "CronSchedule", "next_fire", "next_fires", "parse_cron"]

_NUMBER = re.compile(r"[0-9]+")
_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"],
        start=1,
    )
}
_WEEKDAY_NAMES = {
    name: index for index, name in enumerate(["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"])
}
# Longest month length per month, allowing for February 29.
_MAX_MONTH_DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
# A valid day-of-month/month pair recurs within 8 years (Feb 29: 2096 -> 2104).
_SEARCH_YEARS = 9


class CronError(ValueError):
    """Raised for malformed cron expressions or unsatisfiable searches."""


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day-of-month", 1, 31, {}),
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    # 7 is accepted here and folded to 0 (Sunday) after expansion.
    _FieldSpec("day-of-week", 0, 7, _WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronSchedule:
    """Expanded, sorted value sets for each cron field."""

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]  # 0 = Sunday ... 6 = Saturday
    day_of_month_restricted: bool
    day_of_week_restricted: bool

    def matches_day(self, moment: datetime) -> bool:
        """Return whether ``moment``'s calendar day satisfies the day fields."""
        dom_ok = moment.day in self.days_of_month
        dow_ok = (moment.isoweekday() % 7) in self.days_of_week
        if self.day_of_month_restricted and self.day_of_week_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Return whether ``moment`` (minute resolution) is a fire time."""
        return (
            moment.month in self.months
            and self.matches_day(moment)
            and moment.hour in self.hours
            and moment.minute in self.minutes
        )


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression into a ``CronSchedule``."""
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be a str, got {type(expression).__name__}")
    fields = expression.split()
    if not fields:
        raise CronError("cron expression is empty")
    if len(fields) != len(_FIELDS):
        raise CronError(f"cron expression must have 5 fields, got {len(fields)}: {expression!r}")
    minutes, hours, doms, months, dows = (
        _parse_field(text, spec) for text, spec in zip(fields, _FIELDS)
    )
    schedule = CronSchedule(
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=tuple(sorted({day % 7 for day in dows})),
        day_of_month_restricted=not fields[2].startswith("*"),
        day_of_week_restricted=not fields[4].startswith("*"),
    )
    if not schedule.day_of_week_restricted and not any(
        day <= _MAX_MONTH_DAYS[month - 1] for month in months for day in doms
    ):
        raise CronError(f"cron expression can never fire: {expression!r}")
    return schedule


def next_fire(schedule: CronSchedule | str, after: datetime) -> datetime:
    """Return the first fire time strictly after ``after``, in UTC."""
    schedule = _coerce_schedule(schedule)
    start = _to_utc(after).replace(second=0, microsecond=0)
    try:
        return _search(schedule, start + timedelta(minutes=1))
    except OverflowError:
        raise CronError(f"no fire time after {after.isoformat()} within datetime range") from None


def next_fires(schedule: CronSchedule | str, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` fire times after ``after`` in ascending order."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be an int, got {type(count).__name__}")
    if count < 0:
        raise CronError(f"count must be non-negative, got {count}")
    schedule = _coerce_schedule(schedule)
    _to_utc(after)
    results: list[datetime] = []
    current = after
    for _ in range(count):
        current = next_fire(schedule, current)
        results.append(current)
    return results


def _coerce_schedule(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, str):
        return parse_cron(schedule)
    if not isinstance(schedule, CronSchedule):
        raise TypeError(f"schedule must be a CronSchedule or str, got {type(schedule).__name__}")
    return schedule


def _parse_field(text: str, spec: _FieldSpec) -> tuple[int, ...]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronError(f"empty list item in {spec.name} field {text!r}")
        base, slash, step_text = item.partition("/")
        step = 1
        if slash:
            step = _parse_number(step_text, spec, allow_names=False)
            if step < 1:
                raise CronError(f"step must be at least 1 in {spec.name} field {text!r}")
        if base == "*":
            low, high = spec.low, spec.high
        elif "-" in base:
            start_text, _, end_text = base.partition("-")
            low = _parse_value(start_text, spec)
            high = _parse_value(end_text, spec)
            if low > high:
                raise CronError(f"range start exceeds end in {spec.name} field {text!r}")
        else:
            low = _parse_value(base, spec)
            high = spec.high if slash else low
        values.update(range(low, high + 1, step))
    return tuple(sorted(values))


def _parse_value(text: str, spec: _FieldSpec) -> int:
    value = _parse_number(text, spec, allow_names=True)
    if not spec.low <= value <= spec.high:
        raise CronError(
            f"{spec.name} value {value} out of range {spec.low}-{spec.high}"
        )
    return value


def _parse_number(text: str, spec: _FieldSpec, *, allow_names: bool) -> int:
    if _NUMBER.fullmatch(text):
        return int(text)
    if allow_names and text.upper() in spec.names:
        return spec.names[text.upper()]
    raise CronError(f"invalid {spec.name} token {text!r}")


def _to_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError(f"after must be a datetime, got {type(moment).__name__}")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise CronError("after must be timezone-aware")
    return moment.astimezone(timezone.utc)


def _search(schedule: CronSchedule, candidate: datetime) -> datetime:
    limit_year = candidate.year + _SEARCH_YEARS
    while candidate.year <= limit_year:
        if candidate.month not in schedule.months:
            days_left = monthrange(candidate.year, candidate.month)[1] - candidate.day + 1
            candidate = candidate.replace(hour=0, minute=0) + timedelta(days=days_left)
        elif not schedule.matches_day(candidate):
            candidate = candidate.replace(hour=0, minute=0) + timedelta(days=1)
        elif candidate.hour not in schedule.hours:
            candidate = candidate.replace(minute=0) + timedelta(hours=1)
        elif candidate.minute not in schedule.minutes:
            candidate += timedelta(minutes=1)
        else:
            return candidate
    raise CronError(f"no fire time within {_SEARCH_YEARS} years")
