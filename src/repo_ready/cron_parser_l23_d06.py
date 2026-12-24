"""Strict 5-field cron expression parser and fire-time iterator.

An expression has exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a single
value, or an inclusive range ``a-b``; ``*`` and ranges may carry a step
``/n`` with ``n >= 1``.  Months accept ``JAN``-``DEC`` and weekdays accept
``SUN``-``SAT`` (case-insensitive), including inside ranges.  Anything else
(empty items, reversed or out-of-bounds ranges, zero steps, ``@`` macros,
``?``, ``L``, ``W``, ``#``) raises :class:`CronParseError`.

Day matching follows standard (Vixie) cron semantics: when both the
day-of-month and day-of-week fields are restricted (do not start with ``*``)
a day matches if *either* field matches; otherwise both must match.

All times are UTC.  Naive datetimes are taken to be UTC and aware ones are
converted; every yielded fire time is an aware UTC datetime.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import islice

FIELD_NAMES = ("minute", "hour", "dom", "month", "dow")

_BOUNDS = {
    "minute": (0, 59),
    "hour": (0, 23),
    "dom": (1, 31),
    "month": (1, 12),
    "dow": (0, 7),
}

_MONTH_NAMES = {
    name.upper(): number for number, name in enumerate(calendar.month_abbr) if name
}
_DOW_NAMES = {"SUN": 0, "MON": 1, "TUE": 2, "WED": 3, "THU": 4, "FRI": 5, "SAT": 6}
_NAMES = {"month": _MONTH_NAMES, "dow": _DOW_NAMES}

# Longest possible length of each month (February in a leap year).
_MAX_MONTH_DAYS = {month: calendar.monthrange(2000, month)[1] for month in range(1, 13)}


class CronParseError(ValueError):
    """Raised for malformed cron expressions.

    ``field`` is one of :data:`FIELD_NAMES` (``None`` when the expression as
    a whole is malformed), ``token`` is the offending text and ``reason``
    describes the problem.
    """

    def __init__(self, field: str | None, token: str, reason: str) -> None:
        self.field = field
        self.token = token
        self.reason = reason
        where = field if field is not None else "expression"
        super().__init__(f"{where}: {reason} ({token!r})")


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; value tuples are sorted and de-duplicated."""

    source: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return whether ``day`` satisfies the month, dom and dow fields."""
        if day.month not in self.months:
            return False
        dom_match = day.day in self.days_of_month
        dow_match = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        """Return whether the UTC minute containing ``moment`` is a fire time."""
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime (naive values are UTC)."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression or raise :class:`CronParseError`."""
    if not isinstance(expression, str):
        raise CronParseError(None, repr(expression), "expression must be a string")
    fields = expression.split()
    if len(fields) != len(FIELD_NAMES):
        raise CronParseError(
            None, expression, f"expected 5 fields, got {len(fields)}"
        )
    values = {
        name: _parse_field(name, text) for name, text in zip(FIELD_NAMES, fields)
    }
    days_of_week = tuple(sorted({0 if day == 7 else day for day in values["dow"]}))
    parsed = CronExpression(
        source=expression,
        minutes=values["minute"],
        hours=values["hour"],
        days_of_month=values["dom"],
        months=values["month"],
        days_of_week=days_of_week,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )
    _check_satisfiable(parsed, fields[2])
    return parsed


def _parse_field(name: str, text: str) -> tuple[int, ...]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronParseError(name, text, "empty list item")
        values.update(_parse_item(name, item))
    return tuple(sorted(values))


def _parse_item(name: str, item: str) -> range:
    low, high = _BOUNDS[name]
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not step_text.isdigit() or not step_text.isascii():
            raise CronParseError(name, item, "step must be a positive integer")
        step = int(step_text)
        if step == 0:
            raise CronParseError(name, item, "step must not be zero")
    if base == "*":
        return range(low, high + 1, step)
    start_text, dash, end_text = base.partition("-")
    if not dash and slash:
        raise CronParseError(name, item, "step requires '*' or a range")
    start = _parse_value(name, start_text, item)
    end = _parse_value(name, end_text, item) if dash else start
    if start > end:
        raise CronParseError(name, item, f"range start {start} exceeds end {end}")
    return range(start, end + 1, step)


def _parse_value(name: str, text: str, item: str) -> int:
    low, high = _BOUNDS[name]
    named = _NAMES.get(name, {}).get(text.upper())
    if named is not None:
        return named
    if not text.isdigit() or not text.isascii():
        raise CronParseError(name, item, f"invalid value {text!r}")
    value = int(text)
    if not low <= value <= high:
        raise CronParseError(
            name, item, f"value {value} outside allowed range {low}-{high}"
        )
    return value


def _check_satisfiable(parsed: CronExpression, dom_text: str) -> None:
    """Reject expressions whose day fields can never match any date."""
    if parsed.dow_restricted:
        return
    if any(
        day <= _MAX_MONTH_DAYS[month]
        for month in parsed.months
        for day in parsed.days_of_month
    ):
        return
    raise CronParseError("dom", dom_text, "day never occurs in the selected months")


def iter_fire_times(expression: CronExpression, after: datetime) -> Iterator[datetime]:
    """Yield fire times strictly after ``after`` in ascending order, forever."""
    first = to_utc(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
    day = first.date()
    while True:
        if day.month not in expression.months:
            day = _first_of_next_month(day)
            continue
        if expression.matches_day(day):
            for hour in expression.hours:
                for minute in expression.minutes:
                    candidate = datetime(
                        day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc
                    )
                    if candidate >= first:
                        yield candidate
        day += timedelta(days=1)


def next_fire_times(
    expression: str | CronExpression, after: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` fire times strictly after ``after``."""
    if count < 0:
        raise ValueError("count must be non-negative")
    if isinstance(expression, str):
        expression = parse_cron(expression)
    return list(islice(iter_fire_times(expression, after), count))


def _first_of_next_month(day: date) -> date:
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)
