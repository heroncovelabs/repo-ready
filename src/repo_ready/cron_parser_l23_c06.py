"""Strict 5-field cron expression parser and UTC fire-time iterator.

Expressions have exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a single
value, or a range ``a-b``, optionally followed by a step ``/n``.  A bare
``a/n`` means ``a-max/n``.  Months accept ``JAN``-``DEC`` and weekdays accept
``SUN``-``SAT`` (case-insensitive), including inside ranges.

Day matching follows standard (Vixie) cron semantics: when both the
day-of-month and day-of-week fields are restricted (neither starts with
``*``), a day matches if *either* field matches; otherwise both must match.

Malformed input raises :class:`CronParseError`, which records the offending
field, its text and a machine-readable reason.  Expressions that can never
fire (for example ``0 0 30 2 *``) are rejected at parse time, which also
guarantees that fire-time iteration always terminates.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

FIELD_NAMES = ("minute", "hour", "dom", "month", "dow")

_MONTH_NAMES = {
    name.upper(): number
    for number, name in enumerate(calendar.month_abbr)
    if name
}
_DOW_NAMES = {
    "SUN": 0, "MON": 1, "TUE": 2, "WED": 3, "THU": 4, "FRI": 5, "SAT": 6,
}
# Longest possible length of each month, counting February in leap years.
_MAX_MONTH_DAYS = {month: calendar.monthrange(2000, month)[1] for month in range(1, 13)}


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_SPECS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("dom", 1, 31, {}),
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    _FieldSpec("dow", 0, 7, _DOW_NAMES),
)


class CronParseError(ValueError):
    """A cron expression could not be parsed.

    ``field`` is one of :data:`FIELD_NAMES` (or ``"expression"`` for errors
    about the whole string), ``value`` is the offending text and ``reason`` is
    a short machine-readable code such as ``"zero_step"``.
    """

    def __init__(self, field: str, value: str, reason: str, detail: str) -> None:
        super().__init__(f"{field} field {value!r}: {detail}")
        self.field = field
        self.value = value
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; each field is the set of allowed values."""

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: date) -> bool:
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` in UTC; naive datetimes are taken to be UTC already."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _parse_value(spec: _FieldSpec, text: str, field_text: str) -> int:
    upper = text.upper()
    if upper in spec.names:
        return spec.names[upper]
    if not text.isascii() or not text.isdigit():
        raise CronParseError(
            spec.name, field_text, "invalid_value", f"{text!r} is not a valid value"
        )
    value = int(text)
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            spec.name,
            field_text,
            "out_of_range",
            f"{value} is outside {spec.low}-{spec.high}",
        )
    return value


def _parse_item(spec: _FieldSpec, item: str, field_text: str) -> set[int]:
    if not item:
        raise CronParseError(spec.name, field_text, "empty_item", "empty list item")
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not step_text.isascii() or not step_text.isdigit():
            raise CronParseError(
                spec.name, field_text, "invalid_step", f"{step_text!r} is not a valid step"
            )
        step = int(step_text)
        if step == 0:
            raise CronParseError(spec.name, field_text, "zero_step", "step must be positive")

    if base == "*":
        low, high = spec.low, spec.high
    else:
        start_text, dash, end_text = base.partition("-")
        low = _parse_value(spec, start_text, field_text)
        if dash:
            high = _parse_value(spec, end_text, field_text)
            if low > high:
                raise CronParseError(
                    spec.name,
                    field_text,
                    "invalid_range",
                    f"range start {low} exceeds end {high}",
                )
        else:
            high = spec.high if slash else low
    return set(range(low, high + 1, step))


def _parse_field(spec: _FieldSpec, text: str) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        values |= _parse_item(spec, item, text)
    if spec.name == "dow" and 7 in values:
        values.discard(7)
        values.add(0)
    return frozenset(values)


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression or raise :class:`CronParseError`."""
    fields = expression.split()
    if len(fields) != len(_SPECS):
        raise CronParseError(
            "expression",
            expression,
            "field_count",
            f"expected {len(_SPECS)} fields, got {len(fields)}",
        )
    minutes, hours, doms, months, dows = (
        _parse_field(spec, text) for spec, text in zip(_SPECS, fields)
    )
    parsed = CronExpression(
        source=expression,
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=dows,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )
    if parsed.dom_restricted and not parsed.dow_restricted:
        if not any(day <= _MAX_MONTH_DAYS[month] for day in doms for month in months):
            raise CronParseError(
                "dom", fields[2], "never_fires", "no selected month has these days"
            )
    return parsed


def iter_fire_times(expression: CronExpression, after: datetime) -> Iterator[datetime]:
    """Yield fire times strictly after ``after``, in order, as UTC datetimes."""
    current = to_utc(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
    hours = sorted(expression.hours)
    minutes = sorted(expression.minutes)
    day = current.date()
    first_hour, first_minute = current.hour, current.minute
    while True:
        if day.month not in expression.months:
            day = (day.replace(day=1) + timedelta(days=32)).replace(day=1)
            first_hour = first_minute = 0
            continue
        if expression.matches_day(day):
            for hour in hours:
                if hour < first_hour:
                    continue
                for minute in minutes:
                    if hour == first_hour and minute < first_minute:
                        continue
                    yield datetime(
                        day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc
                    )
        day += timedelta(days=1)
        first_hour = first_minute = 0


def next_fire_times(
    expression: CronExpression | str, after: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` fire times strictly after ``after``."""
    if count < 0:
        raise ValueError("count must be non-negative")
    if isinstance(expression, str):
        expression = parse_cron(expression)
    times = iter_fire_times(expression, after)
    return [next(times) for _ in range(count)]
