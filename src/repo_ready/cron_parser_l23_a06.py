"""Strict 5-field cron expression parser and UTC fire-time iterator.

``parse_cron`` accepts exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items, and every item is one of
``*``, ``N``, ``A-B``, ``*/S``, ``A-B/S`` or ``A/S`` (``A`` up to the field
maximum, stepping by ``S``). Months accept ``JAN``-``DEC`` and weekdays accept
``SUN``-``SAT``, case-insensitively, anywhere a number is allowed. Anything
else (out-of-range values, reversed ranges, zero steps, empty items, wrong
field counts) raises ``CronParseError`` naming the offending field and value.

Day matching follows the classic Vixie cron rule: when both day-of-month and
day-of-week are restricted (neither starts with ``*``) a day matches if
*either* field matches; otherwise both must match, so ``*/2 * FRI`` means
odd-numbered days that are also Fridays.

``iter_fire_times`` and ``next_fire_times`` walk the calendar month by month
in UTC, so month lengths and leap years come straight from ``calendar``. The
Gregorian calendar repeats every 400 years, so an expression that has not
fired within that span (such as ``0 0 30 2 *``) never will, and iteration
stops instead of looping forever.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import islice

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

# A full Gregorian cycle: if nothing fires in this many months, nothing ever will.
SEARCH_HORIZON_MONTHS = 400 * 12


class CronParseError(ValueError):
    """Raised for malformed cron expressions, with the failing field and value."""

    def __init__(self, field: str, value: str, reason: str) -> None:
        super().__init__(f"{field} field {value!r}: {reason}")
        self.field = field
        self.value = value
        self.reason = reason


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
    # 7 is accepted as an alias for Sunday and folded to 0 after parsing.
    _FieldSpec("day_of_week", 0, 7, WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; each field holds its sorted matching values."""

    source: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return whether ``day`` is a firing day, ignoring hour and minute."""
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


def _is_number(token: str) -> bool:
    return token.isascii() and token.isdigit()


def _parse_value(token: str, spec: _FieldSpec, item: str) -> int:
    upper = token.upper()
    if upper in spec.names:
        return spec.names[upper]
    if not _is_number(token):
        raise CronParseError(spec.name, item, f"invalid value {token!r}")
    value = int(token)
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            spec.name, item, f"value {value} outside {spec.low}-{spec.high}"
        )
    return value


def _parse_item(item: str, spec: _FieldSpec) -> set[int]:
    if not item:
        raise CronParseError(spec.name, item, "empty list item")
    base, has_step, step_text = item.partition("/")
    step = 1
    if has_step:
        if not _is_number(step_text):
            raise CronParseError(spec.name, item, f"invalid step {step_text!r}")
        step = int(step_text)
        if step == 0:
            raise CronParseError(spec.name, item, "step must be positive")

    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        low = _parse_value(start_text, spec, item)
        high = _parse_value(end_text, spec, item)
        if low > high:
            raise CronParseError(spec.name, item, f"range start {low} exceeds end {high}")
    else:
        low = _parse_value(base, spec, item)
        high = spec.high if has_step else low
    return set(range(low, high + 1, step))


def _parse_field(text: str, spec: _FieldSpec) -> tuple[int, ...]:
    values: set[int] = set()
    for item in text.split(","):
        values |= _parse_item(item, spec)
    if spec.name == "day_of_week" and 7 in values:
        values.discard(7)
        values.add(0)
    return tuple(sorted(values))


def parse_cron(expression: str) -> CronExpression:
    """Parse a strict 5-field cron expression or raise ``CronParseError``."""
    fields = expression.split()
    if len(fields) != len(_FIELD_SPECS):
        raise CronParseError(
            "expression", expression, f"expected 5 fields, got {len(fields)}"
        )
    minutes, hours, doms, months, dows = (
        _parse_field(text, spec) for text, spec in zip(fields, _FIELD_SPECS)
    )
    return CronExpression(
        source=expression,
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=dows,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def to_utc(moment: datetime) -> datetime:
    """Treat naive datetimes as UTC and convert aware ones to UTC."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def iter_fire_times(
    expression: CronExpression | str, start: datetime, *, inclusive: bool = False
) -> Iterator[datetime]:
    """Yield aware UTC fire times after ``start`` (or at it, if ``inclusive``).

    Naive ``start`` values are interpreted as UTC. The iterator is infinite
    for expressions that fire, and ends if none fires within 400 years.
    """
    expr = parse_cron(expression) if isinstance(expression, str) else expression
    start = to_utc(start)
    cursor = start.replace(second=0, microsecond=0)
    if cursor < start or not inclusive:
        cursor += timedelta(minutes=1)

    year, month = cursor.year, cursor.month
    idle_months = 0
    while idle_months <= SEARCH_HORIZON_MONTHS:
        fired = False
        if month in expr.months:
            for day in range(1, calendar.monthrange(year, month)[1] + 1):
                current = date(year, month, day)
                if current < cursor.date() or not expr.matches_day(current):
                    continue
                for hour in expr.hours:
                    for minute in expr.minutes:
                        fire = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
                        if fire >= cursor:
                            fired = True
                            yield fire
        idle_months = 0 if fired else idle_months + 1
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def next_fire_times(
    expression: CronExpression | str, start: datetime, count: int
) -> list[datetime]:
    """Return up to ``count`` fire times strictly after ``start``."""
    if count < 0:
        raise ValueError("count must be non-negative")
    return list(islice(iter_fire_times(expression, start), count))
