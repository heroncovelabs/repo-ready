"""Strict 5-field cron expression parser and fire-time iterator (stdlib only).

``parse_cron`` accepts exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of elements, where an element is ``*``,
a single value, or a range ``a-b``, optionally followed by a step ``/n``.
A stepped single value ``a/n`` means ``a-<max>/n``. Months accept ``JAN``-
``DEC`` and weekdays ``SUN``-``SAT`` (case-insensitive), also as range ends.
Anything else raises ``CronParseError`` naming the field, value and reason.

Day matching follows standard (Vixie) cron semantics: a day field is
*restricted* unless its text starts with ``*``. When both day-of-month and
day-of-week are restricted, a day matches if either matches (union);
otherwise both must match.

``next_fire_times`` and ``iter_fire_times`` walk UTC datetimes minute by
minute, skipping whole months, days and hours that cannot match, so month
lengths and leap years come straight from the calendar.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

# A satisfiable expression always fires within one 400-year Gregorian cycle.
MAX_SEARCH_YEARS = 400

MONTH_NAMES = {
    name: number
    for number, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
WEEKDAY_NAMES = {
    name: number for number, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}


class CronParseError(ValueError):
    """A cron expression was rejected; ``field`` is None for whole-expression errors."""

    def __init__(self, field: str | None, value: str, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        where = field if field is not None else "expression"
        super().__init__(f"{where}: {reason} ({value!r})")


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


FIELD_SPECS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day_of_month", 1, 31, {}),
    _FieldSpec("month", 1, 12, MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 7, WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronExpression:
    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]  # 0 = Sunday
    dom_restricted: bool
    dow_restricted: bool

    def day_matches(self, day: date) -> bool:
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        moment = as_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and moment.month in self.months
            and self.day_matches(moment.date())
        )


def parse_cron(expression: str) -> CronExpression:
    fields = expression.split()
    if len(fields) != len(FIELD_SPECS):
        raise CronParseError(
            None, expression, f"expected {len(FIELD_SPECS)} fields, got {len(fields)}"
        )
    minutes, hours, doms, months, dows = (
        _parse_field(text, spec) for text, spec in zip(fields, FIELD_SPECS)
    )
    return CronExpression(
        source=expression,
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=frozenset(day % 7 for day in dows),
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _parse_field(text: str, spec: _FieldSpec) -> frozenset[int]:
    values: set[int] = set()
    for element in text.split(","):
        if not element:
            raise CronParseError(spec.name, text, "empty list element")
        values.update(_parse_element(element, spec))
    return frozenset(values)


def _parse_element(element: str, spec: _FieldSpec) -> range:
    base, has_step, step_text = element.partition("/")
    step = 1
    if has_step:
        if not _is_ascii_number(step_text):
            raise CronParseError(spec.name, element, "step must be a positive integer")
        step = int(step_text)
        if step == 0:
            raise CronParseError(spec.name, element, "step must not be zero")

    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        low, high = _parse_value(start_text, spec), _parse_value(end_text, spec)
        if low > high:
            raise CronParseError(spec.name, element, f"range start {low} exceeds end {high}")
    else:
        low = _parse_value(base, spec)
        high = spec.high if has_step else low
    return range(low, high + 1, step)


def _is_ascii_number(text: str) -> bool:
    # str.isdigit() also accepts characters such as "²" that int() rejects.
    return text.isascii() and text.isdigit()


def _parse_value(text: str, spec: _FieldSpec) -> int:
    if _is_ascii_number(text):
        value = int(text)
    elif text.upper() in spec.names:
        return spec.names[text.upper()]
    else:
        raise CronParseError(spec.name, text, "malformed value")
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            spec.name, text, f"value out of range {spec.low}-{spec.high}"
        )
    return value


def as_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime; naive values are taken as UTC."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def iter_fire_times(
    expression: CronExpression, after: datetime, *, inclusive: bool = False
) -> Iterator[datetime]:
    """Yield fire times after ``after`` (or at it, if ``inclusive``) in UTC.

    Stops when the expression can never fire again, e.g. ``0 0 30 2 *``.
    """
    candidate = as_utc(after)
    aligned = candidate.replace(second=0, microsecond=0)
    if not (inclusive and aligned == candidate):
        aligned += timedelta(minutes=1)
    candidate = aligned
    while True:
        fire = _next_match(expression, candidate)
        if fire is None:
            return
        yield fire
        candidate = fire + timedelta(minutes=1)


def next_fire_times(expression: CronExpression, after: datetime, count: int) -> list[datetime]:
    """Return up to ``count`` fire times strictly after ``after``."""
    if count < 0:
        raise ValueError("count must be non-negative")
    return list(itertools.islice(iter_fire_times(expression, after), count))


def _next_match(expression: CronExpression, candidate: datetime) -> datetime | None:
    limit_year = candidate.year + MAX_SEARCH_YEARS
    try:
        while candidate.year <= limit_year:
            if candidate.month not in expression.months:
                start_of_month = candidate.replace(day=1, hour=0, minute=0)
                candidate = (start_of_month + timedelta(days=32)).replace(day=1)
            elif not expression.day_matches(candidate.date()):
                candidate = candidate.replace(hour=0, minute=0) + timedelta(days=1)
            elif candidate.hour not in expression.hours:
                candidate = candidate.replace(minute=0) + timedelta(hours=1)
            elif candidate.minute not in expression.minutes:
                candidate += timedelta(minutes=1)
            else:
                return candidate
    except OverflowError:  # walked past datetime.max
        return None
    return None
