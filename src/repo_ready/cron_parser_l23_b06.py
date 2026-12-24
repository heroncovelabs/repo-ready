"""Strict 5-field cron expression parser and fire-time iterator.

Pure standard library.  An expression has exactly five whitespace-separated
fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a single
value, or a range ``a-b``, optionally followed by a step ``/n``.  A bare value
with a step (``5/15``) means "from that value to the field maximum".  Months
accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT`` (any case), including
inside ranges such as ``MON-FRI``.

Day matching follows the standard (Vixie) cron rule: when both day-of-month
and day-of-week are restricted (the field does not start with ``*``), a day
matches if *either* field matches; otherwise both fields have to match, so
``*/10`` in day-of-month still narrows a day-of-week schedule.

All fire times are timezone-aware UTC datetimes.  Naive inputs are taken to
be UTC already; aware inputs are converted.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import islice
from typing import Any

__all__ = [
    "CronExpression",
    "CronParseError",
    "iter_fire_times",
    "next_fire_times",
    "parse_cron",
    "to_utc",
]

_MONTH_NAMES = {
    name: number
    for number, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_WEEKDAY_NAMES = {
    name: number for number, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}
_NUMBER = re.compile(r"[0-9]+")
_NAME = re.compile(r"[A-Za-z]+")

# Longest run of consecutive non-matching days tolerated before giving up.
# Feb 29 can be eight years away (e.g. 2096 -> 2104), so nine years always
# finds a satisfiable schedule; ``0 0 30 2 *`` and friends never fire.
_MAX_IDLE_DAYS = 9 * 366


class CronParseError(ValueError):
    """Raised for a malformed cron expression.

    ``field`` names the offending field (``None`` when the expression as a
    whole is malformed), ``token`` is the offending text and ``reason`` is a
    short human-readable explanation.
    """

    def __init__(
        self, reason: str, *, expression: str, field: str | None = None, token: str | None = None
    ) -> None:
        self.reason = reason
        self.expression = expression
        self.field = field
        self.token = token
        location = f"field {field!r}" if field else "expression"
        detail = f" at {token!r}" if token is not None else ""
        super().__init__(f"invalid cron {location}{detail}: {reason}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "expression": self.expression,
            "field": self.field,
            "token": self.token,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_FIELD_SPECS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day_of_month", 1, 31, {}),
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 7, _WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; every value tuple is sorted and unique."""

    source: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: date) -> bool:
        if day.month not in self.months:
            return False
        dom_match = day.day in self.days_of_month
        dow_match = day.isoweekday() % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime (naive means UTC)."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression or raise :class:`CronParseError`."""
    if not isinstance(expression, str):
        raise CronParseError("expression must be a string", expression=repr(expression))
    fields = expression.split()
    if len(fields) != len(_FIELD_SPECS):
        raise CronParseError(
            f"expected 5 fields, got {len(fields)}", expression=expression
        )
    values = [
        _parse_field(spec, text, expression) for spec, text in zip(_FIELD_SPECS, fields)
    ]
    minutes, hours, days_of_month, months, days_of_week = values
    return CronExpression(
        source=expression,
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=tuple(sorted({0 if day == 7 else day for day in days_of_week})),
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _parse_field(spec: _FieldSpec, text: str, expression: str) -> tuple[int, ...]:
    def fail(reason: str, token: str) -> CronParseError:
        return CronParseError(reason, expression=expression, field=spec.name, token=token)

    def value(token: str) -> int:
        if _NUMBER.fullmatch(token):
            number = int(token)
        elif _NAME.fullmatch(token) and token.upper() in spec.names:
            number = spec.names[token.upper()]
        else:
            raise fail("not a valid value", token)
        if not spec.low <= number <= spec.high:
            raise fail(f"value out of range {spec.low}-{spec.high}", token)
        return number

    result: set[int] = set()
    for item in text.split(","):
        if not item:
            raise fail("empty list item", text)
        base, has_step, step_text = item.partition("/")
        step = 1
        if has_step:
            if not _NUMBER.fullmatch(step_text):
                raise fail("step must be a positive integer", item)
            step = int(step_text)
            if step == 0:
                raise fail("step must be greater than zero", item)
        if base == "*":
            low, high = spec.low, spec.high
        elif "-" in base:
            start_text, _, end_text = base.partition("-")
            low, high = value(start_text), value(end_text)
            if low > high:
                raise fail("range start is greater than range end", item)
        else:
            low = value(base)
            high = spec.high if has_step else low
        result.update(range(low, high + 1, step))
    return tuple(sorted(result))


def iter_fire_times(
    expression: str | CronExpression, start: datetime, *, inclusive: bool = False
) -> Iterator[datetime]:
    """Yield UTC fire times after ``start`` in ascending order.

    With ``inclusive=True`` a fire time equal to ``start`` is yielded too.
    The iterator ends when no day matches for ``_MAX_IDLE_DAYS`` consecutive
    days (an unsatisfiable schedule such as Feb 30) or the calendar ends.
    """
    cron = parse_cron(expression) if isinstance(expression, str) else expression
    current = to_utc(start)
    on_minute = current.second == 0 and current.microsecond == 0
    if not (inclusive and on_minute):
        current = current.replace(second=0, microsecond=0) + timedelta(minutes=1)

    day = current.date()
    first_day = True
    idle_days = 0
    while idle_days < _MAX_IDLE_DAYS:
        if cron.matches_day(day):
            idle_days = 0
            for hour in cron.hours:
                if first_day and hour < current.hour:
                    continue
                for minute in cron.minutes:
                    if first_day and hour == current.hour and minute < current.minute:
                        continue
                    yield datetime(day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc)
        else:
            idle_days += 1
        first_day = False
        if day == date.max:
            return
        day += timedelta(days=1)


def next_fire_times(
    expression: str | CronExpression, start: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` UTC fire times strictly after ``start``.

    Fewer than ``count`` times are returned only for schedules that can never
    fire again (see :func:`iter_fire_times`).
    """
    if count < 0:
        raise ValueError("count must be non-negative")
    return list(islice(iter_fire_times(expression, start), count))
