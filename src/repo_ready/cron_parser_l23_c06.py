"""Strict 5-field cron expression parser and fire-time iterator.

Expressions have exactly five whitespace-separated fields: minute, hour,
day-of-month, month and day-of-week.  Each field is a comma-separated list of
items, where an item is ``*``, a value, a range ``a-b`` or one of those
followed by a step ``/n``.  ``a/n`` is shorthand for ``a-<max>/n``.  Months
accept ``jan``..``dec`` and weekdays ``sun``..``sat`` (case-insensitive);
weekday ``7`` is an alias for Sunday (``0``).

Day matching follows the classic Vixie cron rule: when both day-of-month and
day-of-week are restricted (neither field starts with ``*``) a day matches if
*either* field matches; otherwise both must match, which reduces to the
restricted field alone.

All fire times are computed in UTC.  Naive datetimes are interpreted as UTC.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from itertools import islice

_MONTH_NAMES = {
    name.lower(): number
    for number, name in enumerate(calendar.month_abbr)
    if name
}
_WEEKDAY_NAMES = {
    "sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6,
}


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_SPECS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day_of_month", 1, 31, {}),
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 7, _WEEKDAY_NAMES),
)


class CronParseError(ValueError):
    """Raised for malformed cron expressions.

    ``field`` names the offending field (or ``"expression"`` for structural
    problems), ``token`` is the offending text and ``reason`` explains why it
    was rejected.
    """

    def __init__(self, field: str, token: str, reason: str) -> None:
        self.field = field
        self.token = token
        self.reason = reason
        super().__init__(f"{field}: {reason} ({token!r})")


@dataclass(frozen=True)
class CronExpression:
    source: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool

    def matches_date(self, day: date) -> bool:
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = day.isoweekday() % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_date(moment.date())
        )

    def iter_fire_times(self, after: datetime) -> Iterator[datetime]:
        """Yield fire times strictly after ``after``, in ascending order."""
        first = to_utc(after).replace(second=0, microsecond=0)
        first += timedelta(minutes=1)
        day = first.date()
        while True:
            if self.matches_date(day):
                for hour in self.hours:
                    for minute in self.minutes:
                        fire = datetime(
                            day.year, day.month, day.day, hour, minute,
                            tzinfo=UTC,
                        )
                        if fire >= first:
                            yield fire
            day += timedelta(days=1)


def to_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def parse_cron(text: str) -> CronExpression:
    fields = text.split()
    if len(fields) != len(_SPECS):
        raise CronParseError(
            "expression", text,
            f"expected {len(_SPECS)} fields, got {len(fields)}",
        )
    values = [_parse_field(raw, spec) for raw, spec in zip(fields, _SPECS)]
    minutes, hours, doms, months, dows = values
    dows = tuple(sorted({0 if day == 7 else day for day in dows}))
    expression = CronExpression(
        source=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=dows,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )
    _check_satisfiable(expression, fields[2])
    return expression


def next_fire_times(
    expression: CronExpression | str, after: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` UTC fire times strictly after ``after``."""
    if count < 0:
        raise ValueError("count must be non-negative")
    if isinstance(expression, str):
        expression = parse_cron(expression)
    return list(islice(expression.iter_fire_times(after), count))


def _parse_field(raw: str, spec: _FieldSpec) -> tuple[int, ...]:
    result: set[int] = set()
    for item in raw.split(","):
        result.update(_parse_item(item, spec))
    return tuple(sorted(result))


def _parse_item(item: str, spec: _FieldSpec) -> range:
    if not item:
        raise CronParseError(spec.name, item, "empty list item")
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not step_text.isdigit():
            raise CronParseError(spec.name, item, "step must be a number")
        step = int(step_text)
        if step == 0:
            raise CronParseError(spec.name, item, "step must not be zero")
    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        low_text, _, high_text = base.partition("-")
        low = _parse_value(low_text, item, spec)
        high = _parse_value(high_text, item, spec)
        if low > high:
            raise CronParseError(
                spec.name, item, f"range start {low} exceeds end {high}"
            )
    else:
        low = _parse_value(base, item, spec)
        high = spec.high if slash else low
    return range(low, high + 1, step)


def _parse_value(text: str, item: str, spec: _FieldSpec) -> int:
    lowered = text.lower()
    if lowered in spec.names:
        return spec.names[lowered]
    if not text.isdigit():
        raise CronParseError(spec.name, item, f"invalid value {text!r}")
    value = int(text)
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            spec.name, item,
            f"value {value} outside {spec.low}-{spec.high}",
        )
    return value


def _check_satisfiable(expression: CronExpression, raw_dom: str) -> None:
    """Reject day-of-month/month combinations that can never occur."""
    if expression.dow_restricted and expression.dom_restricted:
        return
    longest = max(
        calendar.monthrange(2000, month)[1] for month in expression.months
    )
    if min(expression.days_of_month) > longest:
        raise CronParseError(
            "day_of_month", raw_dom, "day never occurs in the selected months"
        )
