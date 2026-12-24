"""Strict 5-field cron expression parser and UTC fire-time iterator.

An expression has exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a single
value, or a range ``a-b``, optionally followed by a step ``/n`` (``a/n`` means
``a-max/n``).  Months accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT``,
case-insensitively.  Invalid input raises :class:`CronParseError`, which
carries the offending field name and a reason.

Day matching follows the standard (Vixie) rule: when both day-of-month and
day-of-week are restricted (their text does not start with ``*``) a day
matches if *either* field matches; otherwise both must match.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import islice

# A Gregorian calendar repeats every 400 years, so a schedule with no fire
# time inside that horizon never fires.
MAX_SEARCH_YEARS = 400

MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
WEEKDAY_NAMES = {
    name: index for index, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day_of_month", 1, 31, {}),
    _FieldSpec("month", 1, 12, MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 7, WEEKDAY_NAMES),
)


class CronParseError(ValueError):
    """Raised for malformed cron expressions.

    ``field`` names the offending field (or ``"expression"`` for structural
    problems) and ``reason`` describes the failure.
    """

    def __init__(self, field: str, reason: str) -> None:
        super().__init__(f"{field}: {reason}")
        self.field = field
        self.reason = reason


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; weekdays are normalised to 0 (Sunday)-6."""

    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, year: int, month: int, day: int) -> bool:
        """Return whether the given calendar day satisfies the day fields."""
        if month not in self.months:
            return False
        # datetime.weekday() is Monday=0; cron uses Sunday=0.
        weekday = (calendar.weekday(year, month, day) + 1) % 7
        dom_match = day in self.days_of_month
        dow_match = weekday in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        """Return whether ``moment`` (to minute precision) is a fire time."""
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.year, moment.month, moment.day)
        )


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression into a :class:`CronExpression`."""
    if not isinstance(expression, str):
        raise CronParseError("expression", "expression must be a string")
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise CronParseError(
            "expression", f"expected {len(_FIELDS)} fields, got {len(parts)}"
        )
    minutes, hours, dom, months, dow = (
        _parse_field(text, spec) for text, spec in zip(parts, _FIELDS)
    )
    return CronExpression(
        minutes=minutes,
        hours=hours,
        days_of_month=dom,
        months=months,
        days_of_week=frozenset(value % 7 for value in dow),
        dom_restricted=not parts[2].startswith("*"),
        dow_restricted=not parts[4].startswith("*"),
    )


def _parse_field(text: str, spec: _FieldSpec) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronParseError(spec.name, "empty list item")
        values.update(_parse_item(item, spec))
    return frozenset(values)


def _parse_item(item: str, spec: _FieldSpec) -> range:
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not _is_ascii_number(step_text):
            raise CronParseError(spec.name, f"invalid step {step_text!r}")
        step = int(step_text)
        if step == 0:
            raise CronParseError(spec.name, "step must be positive")

    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        low_text, _, high_text = base.partition("-")
        low = _parse_value(low_text, spec)
        high = _parse_value(high_text, spec)
        if low > high:
            raise CronParseError(spec.name, f"range start {low} exceeds end {high}")
    else:
        low = _parse_value(base, spec)
        high = spec.high if slash else low
    return range(low, high + 1, step)


def _parse_value(text: str, spec: _FieldSpec) -> int:
    upper = text.upper()
    if upper in spec.names:
        return spec.names[upper]
    if not _is_ascii_number(text):
        raise CronParseError(spec.name, f"invalid value {text!r}")
    value = int(text)
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            spec.name, f"value {value} outside {spec.low}-{spec.high}"
        )
    return value


def _is_ascii_number(text: str) -> bool:
    # str.isdigit() alone accepts characters such as "²" that int() rejects.
    return text.isascii() and text.isdigit()


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime; naive values are taken as UTC."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def iter_fire_times(cron: CronExpression | str, after: datetime) -> Iterator[datetime]:
    """Yield fire times strictly after ``after`` in ascending order, as UTC.

    The iterator stops once no fire time exists within
    :data:`MAX_SEARCH_YEARS` of the previous candidate (e.g. ``0 0 30 2 *``).
    """
    if isinstance(cron, str):
        cron = parse_cron(cron)
    current = to_utc(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
    while True:
        found = _next_match(cron, current)
        if found is None:
            return
        yield found
        current = found + timedelta(minutes=1)


def next_fire_times(
    cron: CronExpression | str, after: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` fire times strictly after ``after``."""
    if count < 0:
        raise ValueError("count must be non-negative")
    return list(islice(iter_fire_times(cron, after), count))


def _next_match(cron: CronExpression, start: datetime) -> datetime | None:
    """Return the first fire time at or after ``start`` (minute-aligned UTC)."""
    limit_year = start.year + MAX_SEARCH_YEARS
    current = start
    while current.year <= limit_year:
        if not cron.matches_day(current.year, current.month, current.day):
            if current.month not in cron.months:
                current = _first_of_next_month(current)
            else:
                current = current.replace(hour=0, minute=0) + timedelta(days=1)
            continue
        if current.hour not in cron.hours:
            current = current.replace(minute=0) + timedelta(hours=1)
            continue
        if current.minute not in cron.minutes:
            current += timedelta(minutes=1)
            continue
        return current
    return None


def _first_of_next_month(moment: datetime) -> datetime:
    if moment.month == 12:
        return moment.replace(year=moment.year + 1, month=1, day=1, hour=0, minute=0)
    return moment.replace(month=moment.month + 1, day=1, hour=0, minute=0)
