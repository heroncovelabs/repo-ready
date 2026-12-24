"""Strict 5-field cron expression parser and UTC fire-time iterator.

``parse_cron`` accepts exactly five whitespace-separated fields
(minute, hour, day-of-month, month, day-of-week). Each field is a
comma-separated list of items, where an item is ``*``, a value, a range
``a-b``, or any of those followed by a step ``/n``. ``a/n`` is shorthand
for ``a-<max>/n``. Months accept ``JAN``-``DEC`` and weekdays accept
``SUN``-``SAT`` (case-insensitive); weekday ``7`` is an alias for Sunday.

Day matching follows the classic Vixie cron rule: when both the
day-of-month and day-of-week fields are restricted (do not start with
``*``), a day matches if *either* field matches; otherwise both must match.

Malformed input raises ``CronParseError``, which carries the offending
field name, the raw field text, and a reason. Only the standard library is
used.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronExpression",
    "CronParseError",
    "iter_fire_times",
    "next_fire_times",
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

# (name, minimum, maximum, names) per field, in expression order.
_FIELDS = (
    ("minute", 0, 59, {}),
    ("hour", 0, 23, {}),
    ("day_of_month", 1, 31, {}),
    ("month", 1, 12, _MONTH_NAMES),
    ("day_of_week", 0, 7, _WEEKDAY_NAMES),
)

# Longest possible length of each month (February counts its leap day).
_MAX_MONTH_DAYS = {month: calendar.monthrange(2000, month)[1] for month in range(1, 13)}

# Every dom/month combination recurs within one 400-year Gregorian cycle.
_SEARCH_HORIZON_YEARS = 400


class CronParseError(ValueError):
    """Structured error describing why a cron expression was rejected."""

    def __init__(self, field: str, value: str, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(f"{field}: {reason} (got {value!r})")


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression with the allowed values of each field."""

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: datetime) -> bool:
        """Return whether the calendar day of ``day`` is selected."""
        if day.month not in self.months:
            return False
        dom_match = day.day in self.days_of_month
        # Python: Monday == 0; cron: Sunday == 0.
        dow_match = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        """Return whether ``moment`` (to the minute) is a fire time."""
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment)
        )


def _parse_value(text: str, field: str, raw: str, low: int, high: int, names: dict[str, int]) -> int:
    upper = text.upper()
    if upper in names:
        return names[upper]
    if not text.isdigit():
        raise CronParseError(field, raw, f"invalid value {text!r}")
    value = int(text)
    if not low <= value <= high:
        raise CronParseError(field, raw, f"value {value} outside {low}-{high}")
    return value


def _parse_field(raw: str, field: str, low: int, high: int, names: dict[str, int]) -> frozenset[int]:
    values: set[int] = set()
    for item in raw.split(","):
        if not item:
            raise CronParseError(field, raw, "empty list item")
        base, slash, step_text = item.partition("/")
        step = 1
        if slash:
            if not step_text.isdigit():
                raise CronParseError(field, raw, f"invalid step {step_text!r}")
            step = int(step_text)
            if step == 0:
                raise CronParseError(field, raw, "step must be positive")
        if base == "*":
            start, end = low, high
        elif "-" in base:
            start_text, _, end_text = base.partition("-")
            start = _parse_value(start_text, field, raw, low, high, names)
            end = _parse_value(end_text, field, raw, low, high, names)
            if start > end:
                raise CronParseError(field, raw, f"range start {start} exceeds end {end}")
        else:
            start = _parse_value(base, field, raw, low, high, names)
            end = high if slash else start
        values.update(range(start, end + 1, step))
    return frozenset(values)


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression, raising ``CronParseError`` if invalid."""
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise CronParseError(
            "expression", expression, f"expected {len(_FIELDS)} fields, found {len(parts)}"
        )
    minutes, hours, doms, months, dows = (
        _parse_field(raw, name, low, high, names)
        for raw, (name, low, high, names) in zip(parts, _FIELDS)
    )
    dows = frozenset(day % 7 for day in dows)
    dom_restricted = not parts[2].startswith("*")
    dow_restricted = not parts[4].startswith("*")
    if not (dom_restricted and dow_restricted) and not any(
        min(doms) <= _MAX_MONTH_DAYS[month] for month in months
    ):
        raise CronParseError("day_of_month", parts[2], "no selected month has such a day")
    return CronExpression(
        source=expression,
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=dows,
        dom_restricted=dom_restricted,
        dow_restricted=dow_restricted,
    )


def _to_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def iter_fire_times(expression: CronExpression | str, after: datetime) -> Iterator[datetime]:
    """Yield UTC fire times strictly after ``after`` in ascending order.

    Naive datetimes are interpreted as UTC; aware ones are converted.
    """
    cron = parse_cron(expression) if isinstance(expression, str) else expression
    current = _to_utc(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
    minutes = sorted(cron.minutes)
    hours = sorted(cron.hours)
    last_year = current.year + _SEARCH_HORIZON_YEARS
    year, month, first_day = current.year, current.month, current.day
    while year <= last_year:
        if month in cron.months:
            for day in range(first_day, calendar.monthrange(year, month)[1] + 1):
                midnight = datetime(year, month, day, tzinfo=timezone.utc)
                if not cron.matches_day(midnight):
                    continue
                for hour in hours:
                    for minute in minutes:
                        candidate = midnight.replace(hour=hour, minute=minute)
                        if candidate >= current:
                            yield candidate
        first_day = 1
        month += 1
        if month > 12:
            year, month = year + 1, 1


def next_fire_times(expression: CronExpression | str, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` UTC fire times strictly after ``after``."""
    if count < 0:
        raise ValueError("count must be non-negative")
    times: list[datetime] = []
    for moment in iter_fire_times(expression, after):
        if len(times) == count:
            break
        times.append(moment)
    return times
