"""Strict 5-field cron expression parser and UTC fire-time iterator.

Fields are ``minute hour day-of-month month day-of-week``. Each field accepts
``*``, single values, ``a-b`` ranges, ``/n`` steps and comma-separated lists;
the month and weekday fields also accept three-letter English names. Weekday
``7`` is an alias for Sunday (``0``).

Day matching follows the standard cron rule: when both day-of-month and
day-of-week are restricted (not a bare ``*``), a day matches if *either*
field matches; otherwise both must match. Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import islice

MONTH_NAMES = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
WEEKDAY_NAMES = ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT")

# Longest possible length of each month (February in a leap year).
_MAX_MONTH_DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

# A full Gregorian cycle; any satisfiable expression fires within it.
MAX_SEARCH_YEARS = 400


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("dom", 1, 31, {}),
    _FieldSpec("month", 1, 12, {name: index for index, name in enumerate(MONTH_NAMES, start=1)}),
    _FieldSpec("dow", 0, 7, {name: index for index, name in enumerate(WEEKDAY_NAMES)}),
)


class CronParseError(ValueError):
    """A cron expression was rejected; ``field`` is ``"expression"`` for arity errors."""

    def __init__(self, field: str, value: str, reason: str) -> None:
        super().__init__(f"{field}: {reason} ({value!r})")
        self.field = field
        self.value = value
        self.reason = reason

    def to_dict(self) -> dict[str, str]:
        return {"field": self.field, "value": self.value, "reason": self.reason}


@dataclass(frozen=True)
class CronExpression:
    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, moment: datetime) -> bool:
        dom_match = moment.day in self.days
        dow_match = _cron_weekday(moment) in self.weekdays
        if self.dom_restricted and self.dow_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and moment.month in self.months
            and self.matches_day(moment)
        )


def _cron_weekday(moment: datetime) -> int:
    # datetime.weekday() is Monday=0; cron is Sunday=0.
    return (moment.weekday() + 1) % 7


def _parse_value(text: str, spec: _FieldSpec) -> int:
    if text.isdigit() and text.isascii():
        value = int(text)
    elif text.upper() in spec.names:
        value = spec.names[text.upper()]
    else:
        raise CronParseError(spec.name, text, "malformed value")
    if not spec.low <= value <= spec.high:
        raise CronParseError(spec.name, text, f"value out of range {spec.low}-{spec.high}")
    return value


def _parse_item(item: str, spec: _FieldSpec) -> set[int]:
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not (step_text.isdigit() and step_text.isascii()):
            raise CronParseError(spec.name, item, "malformed step")
        step = int(step_text)
        if step == 0:
            raise CronParseError(spec.name, item, "step must be positive")
    if base == "*":
        start, end = spec.low, spec.high
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        start, end = _parse_value(start_text, spec), _parse_value(end_text, spec)
        if start > end:
            raise CronParseError(spec.name, item, "range start exceeds range end")
    else:
        start = _parse_value(base, spec)
        # "5/15" means "from 5 to the field maximum, every 15".
        end = spec.high if slash else start
    return set(range(start, end + 1, step))


def _parse_field(text: str, spec: _FieldSpec) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronParseError(spec.name, text, "empty list item")
        values |= _parse_item(item, spec)
    if spec.name == "dow" and 7 in values:
        values.discard(7)
        values.add(0)
    return frozenset(values)


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression, raising :class:`CronParseError` on any defect."""
    fields = expression.split()
    if len(fields) != len(_FIELDS):
        raise CronParseError("expression", expression, f"expected 5 fields, got {len(fields)}")
    minutes, hours, days, months, weekdays = (
        _parse_field(text, spec) for text, spec in zip(fields, _FIELDS)
    )
    dom_restricted = fields[2] != "*"
    dow_restricted = fields[4] != "*"
    if not dow_restricted and not any(day <= _MAX_MONTH_DAYS[month - 1] for day in days for month in months):
        raise CronParseError("dom", fields[2], "day never occurs in the selected months")
    return CronExpression(
        source=expression,
        minutes=minutes,
        hours=hours,
        days=days,
        months=months,
        weekdays=weekdays,
        dom_restricted=dom_restricted,
        dow_restricted=dow_restricted,
    )


def to_utc(moment: datetime) -> datetime:
    """Interpret naive datetimes as UTC and convert aware ones to UTC."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def _next_month(moment: datetime) -> datetime:
    if moment.month == 12:
        return moment.replace(year=moment.year + 1, month=1, day=1, hour=0, minute=0)
    return moment.replace(month=moment.month + 1, day=1, hour=0, minute=0)


def iter_fire_times(
    expression: CronExpression | str, start: datetime, *, inclusive: bool = False
) -> Iterator[datetime]:
    """Yield UTC fire times after ``start`` (or at it when ``inclusive``) in order.

    Naive datetimes are interpreted as UTC. Seconds are truncated.
    """
    cron = parse_cron(expression) if isinstance(expression, str) else expression
    origin = to_utc(start)
    moment = origin.replace(second=0, microsecond=0)
    if not (inclusive and moment == origin):
        moment += timedelta(minutes=1)
    year_limit = moment.year + MAX_SEARCH_YEARS
    while True:
        if moment.year > year_limit:
            raise ValueError(f"no fire time for {cron.source!r} within {MAX_SEARCH_YEARS} years")
        if moment.month not in cron.months:
            moment = _next_month(moment)
        elif not cron.matches_day(moment):
            moment = (moment + timedelta(days=1)).replace(hour=0, minute=0)
        elif moment.hour not in cron.hours:
            moment = (moment + timedelta(hours=1)).replace(minute=0)
        elif moment.minute not in cron.minutes:
            moment += timedelta(minutes=1)
        else:
            yield moment
            moment += timedelta(minutes=1)


def next_fire_times(expression: CronExpression | str, start: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` UTC fire times strictly after ``start``."""
    if count < 0:
        raise ValueError("count must be non-negative")
    return list(islice(iter_fire_times(expression, start), count))
