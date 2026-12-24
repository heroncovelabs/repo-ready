"""Strict 5-field cron expression parser and UTC fire-time iterator.

``parse_cron`` accepts exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items, where an item is ``*``, a
single value, or a range ``a-b``, optionally followed by a step ``/n``. A
stepped single value ``a/n`` means ``a-max/n``. Months accept ``JAN``-``DEC``
and weekdays ``SUN``-``SAT`` (case-insensitive), including inside ranges.
Wrap-around ranges such as ``FRI-MON``, zero steps, out-of-range values and
malformed items raise ``CronParseError``, which records the offending field,
its text and the reason.

Day matching follows the standard Vixie cron rule: when both the
day-of-month and day-of-week fields are restricted (do not start with
``*``), a day matches if *either* field matches; otherwise both must match.

``next_fire_times`` and ``iter_fire_times`` walk the calendar in UTC, so
month lengths and leap years are handled by ``datetime.date`` itself and the
results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

# 400 Gregorian years: the full weekday/leap-year cycle. A schedule that does
# not fire within this horizon never fires at all.
SEARCH_HORIZON = timedelta(days=146097)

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

_ITEM_RE = re.compile(r"^(?P<base>\*|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?)(?:/(?P<step>[^/]*))?$")


class CronParseError(ValueError):
    """A cron expression could not be parsed.

    ``field`` names the offending field (``None`` for whole-expression
    problems such as a wrong field count), ``text`` is the offending source
    text and ``reason`` is a short human-readable explanation.
    """

    def __init__(self, field: str | None, text: str, reason: str) -> None:
        self.field = field
        self.text = text
        self.reason = reason
        location = f"{field} field" if field else "expression"
        super().__init__(f"invalid {location} {text!r}: {reason}")

    def to_dict(self) -> dict[str, str | None]:
        return {"field": self.field, "text": self.text, "reason": self.reason}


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
    _FieldSpec("month", 1, 12, MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 7, WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; every field holds its sorted allowed values."""

    source: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]  # 0 = Sunday; 7 is folded into 0
    day_of_month_restricted: bool
    day_of_week_restricted: bool

    def matches_day(self, day: date) -> bool:
        if day.month not in self.months:
            return False
        dom_match = day.day in self.days_of_month
        dow_match = (day.weekday() + 1) % 7 in self.days_of_week
        if self.day_of_month_restricted and self.day_of_week_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        moment = as_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )


def as_utc(moment: datetime) -> datetime:
    """Return ``moment`` in UTC; naive datetimes are taken to already be UTC."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def _parse_value(token: str, spec: _FieldSpec, field_text: str) -> int:
    if token.isdigit():
        value = int(token)
    elif token.upper() in spec.names:
        value = spec.names[token.upper()]
    else:
        raise CronParseError(spec.name, field_text, f"unrecognised value {token!r}")
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            spec.name, field_text, f"value {value} outside {spec.low}-{spec.high}"
        )
    return value


def _parse_field(text: str, spec: _FieldSpec) -> set[int]:
    values: set[int] = set()
    for item in text.split(","):
        match = _ITEM_RE.match(item)
        if match is None:
            raise CronParseError(spec.name, text, f"malformed item {item!r}")
        base, step_text = match.group("base"), match.group("step")

        step = 1
        if step_text is not None:
            if not step_text.isdigit():
                raise CronParseError(spec.name, text, f"step {step_text!r} is not a number")
            step = int(step_text)
            if step == 0:
                raise CronParseError(spec.name, text, "step must be greater than zero")

        if base == "*":
            start, end = spec.low, spec.high
        elif "-" in base:
            low_text, high_text = base.split("-")
            start = _parse_value(low_text, spec, text)
            end = _parse_value(high_text, spec, text)
            if start > end:
                raise CronParseError(spec.name, text, f"range {base!r} has start after end")
        else:
            start = _parse_value(base, spec, text)
            end = spec.high if step_text is not None else start

        values.update(range(start, end + 1, step))
    return values


def parse_cron(expression: str) -> CronExpression:
    """Parse a strict 5-field cron expression or raise ``CronParseError``."""
    fields = expression.split()
    if len(fields) != len(_FIELD_SPECS):
        raise CronParseError(
            None, expression, f"expected {len(_FIELD_SPECS)} fields, got {len(fields)}"
        )
    minutes, hours, doms, months, dows = (
        _parse_field(text, spec) for text, spec in zip(fields, _FIELD_SPECS)
    )
    dows = {value % 7 for value in dows}
    return CronExpression(
        source=expression,
        minutes=tuple(sorted(minutes)),
        hours=tuple(sorted(hours)),
        days_of_month=tuple(sorted(doms)),
        months=tuple(sorted(months)),
        days_of_week=tuple(sorted(dows)),
        day_of_month_restricted=not fields[2].startswith("*"),
        day_of_week_restricted=not fields[4].startswith("*"),
    )


def _first_time_at_or_after(expr: CronExpression, earliest: time) -> time | None:
    for hour in expr.hours:
        if hour < earliest.hour:
            continue
        floor = earliest.minute if hour == earliest.hour else 0
        for minute in expr.minutes:
            if minute >= floor:
                return time(hour, minute)
    return None


def _next_at_or_after(expr: CronExpression, moment: datetime) -> datetime:
    day = moment.date()
    limit = day + SEARCH_HORIZON
    earliest = moment.time()
    while day < limit:
        if day.month not in expr.months:
            # Jump straight to the first day of the next month.
            day = (day.replace(day=1) + timedelta(days=32)).replace(day=1)
            earliest = time(0, 0)
            continue
        if expr.matches_day(day):
            fire_time = _first_time_at_or_after(expr, earliest)
            if fire_time is not None:
                return datetime.combine(day, fire_time, tzinfo=UTC)
        day += timedelta(days=1)
        earliest = time(0, 0)
    raise ValueError(f"cron expression {expr.source!r} never fires")


def iter_fire_times(
    expr: CronExpression | str, start: datetime, *, inclusive: bool = False
) -> Iterator[datetime]:
    """Yield UTC fire times after ``start`` (or at it, when ``inclusive``)."""
    if isinstance(expr, str):
        expr = parse_cron(expr)
    start = as_utc(start)
    current = start.replace(second=0, microsecond=0)
    if not inclusive or current != start:
        current += timedelta(minutes=1)
    while True:
        fire = _next_at_or_after(expr, current)
        yield fire
        current = fire + timedelta(minutes=1)


def next_fire_times(
    expr: CronExpression | str, start: datetime, count: int, *, inclusive: bool = False
) -> list[datetime]:
    """Return the next ``count`` UTC fire times after ``start``."""
    if count < 0:
        raise ValueError("count must not be negative")
    iterator = iter_fire_times(expr, start, inclusive=inclusive)
    return [next(iterator) for _ in range(count)]
