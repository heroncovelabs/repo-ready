"""Strict 5-field cron expression parser and UTC fire-time iterator.

:func:`parse_cron` accepts exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a value,
or a range ``a-b``, optionally followed by a step ``/n``; ``a/n`` means
``a-<max>/n``.  Months accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT``
(case-insensitive) wherever a number is allowed.  Anything else -- empty
items, out-of-range values, reversed ranges, zero steps, macros such as
``@daily`` -- raises :class:`CronParseError`, which records the offending
field and text.

Day matching follows Vixie/ISC cron: when both day-of-month and day-of-week
are restricted (neither field starts with ``*``) a day matches if *either*
field matches; otherwise both must match.

:func:`iter_fire_times` and :func:`next_fire_times` walk forward minute by
minute (skipping whole months, days and hours that cannot match) over UTC
datetimes, so results are deterministic and honour month lengths and leap
years.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import islice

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
# Longest possible length of each month (February counts its leap day).
_MAX_MONTH_DAYS = {1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
# Safety bound for hand-built expressions that can never fire; any parsed
# expression fires at least once every 8 years (Feb 29 across 2100).
_MAX_SEARCH_YEARS = 400
_ONE_MINUTE = timedelta(minutes=1)


class CronParseError(ValueError):
    """Raised for malformed cron expressions.

    ``field`` names the offending field (or ``"expression"`` for problems with
    the expression as a whole), ``value`` is the offending text and ``reason``
    explains what is wrong.
    """

    def __init__(self, field: str, value: str, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(f"{field}: {reason} in {value!r}")


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: Mapping[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day_of_month", 1, 31, {}),
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 7, _WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; day-of-week values use 0 for Sunday."""

    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    day_of_month_wildcard: bool
    day_of_week_wildcard: bool
    source: str = ""

    def day_matches(self, day: date) -> bool:
        """Return whether ``day`` satisfies the day-of-month/day-of-week rule."""
        dom_match = day.day in self.days_of_month
        dow_match = (day.weekday() + 1) % 7 in self.days_of_week
        if self.day_of_month_wildcard or self.day_of_week_wildcard:
            return dom_match and dow_match
        return dom_match or dow_match

    def matches(self, moment: datetime) -> bool:
        """Return whether the minute containing ``moment`` (in UTC) fires."""
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and moment.month in self.months
            and self.day_matches(moment.date())
        )


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression, raising :class:`CronParseError`."""
    if not isinstance(expression, str):
        raise CronParseError("expression", repr(expression), "expression must be a string")
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise CronParseError(
            "expression", expression, f"expected {len(_FIELDS)} fields, got {len(parts)}"
        )
    minutes, hours, days_of_month, months, days_of_week = (
        _parse_field(spec, text) for spec, text in zip(_FIELDS, parts)
    )
    days_of_week = frozenset(0 if value == 7 else value for value in days_of_week)
    cron = CronExpression(
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=days_of_week,
        day_of_month_wildcard=parts[2].startswith("*"),
        day_of_week_wildcard=parts[4].startswith("*"),
        source=" ".join(parts),
    )
    if cron.day_of_week_wildcard and not any(
        day <= _MAX_MONTH_DAYS[month] for month in months for day in days_of_month
    ):
        raise CronParseError(
            "day_of_month", parts[2], f"no listed day exists in month(s) {parts[3]!r}"
        )
    return cron


def _parse_field(spec: _FieldSpec, text: str) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronParseError(spec.name, text, "empty list item")
        values.update(_parse_item(spec, item))
    return frozenset(values)


def _parse_item(spec: _FieldSpec, item: str) -> range:
    base, has_step, step_text = item.partition("/")
    step = 1
    if has_step:
        step = _parse_number(spec, item, step_text, "step")
        if step == 0:
            raise CronParseError(spec.name, item, "step must be positive")
    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        low = _parse_value(spec, item, start_text)
        high = _parse_value(spec, item, end_text)
        if low > high:
            raise CronParseError(spec.name, item, f"range start {low} exceeds end {high}")
    else:
        low = _parse_value(spec, item, base)
        high = spec.high if has_step else low
    return range(low, high + 1, step)


def _parse_value(spec: _FieldSpec, item: str, text: str) -> int:
    named = spec.names.get(text.upper())
    value = named if named is not None else _parse_number(spec, item, text, "value")
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            spec.name, item, f"value {value} outside {spec.low}-{spec.high}"
        )
    return value


def _parse_number(spec: _FieldSpec, item: str, text: str, what: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise CronParseError(spec.name, item, f"invalid {what} {text!r}")
    return int(text)


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime; naive values count as UTC."""
    if not isinstance(moment, datetime):
        raise TypeError(f"expected datetime, got {type(moment).__name__}")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def iter_fire_times(
    expression: CronExpression | str, start: datetime, *, inclusive: bool = False
) -> Iterator[datetime]:
    """Yield aware UTC fire times after ``start`` in ascending order.

    ``start`` itself is yielded only when ``inclusive`` is true and it falls
    exactly on a matching minute.  Naive datetimes are treated as UTC.
    """
    cron = parse_cron(expression) if isinstance(expression, str) else expression
    start = to_utc(start)
    candidate = start.replace(second=0, microsecond=0)
    if not inclusive or candidate != start:
        candidate += _ONE_MINUTE
    give_up_year = candidate.year + _MAX_SEARCH_YEARS
    while True:
        if candidate.year > give_up_year:
            raise ValueError(f"cron expression {cron.source!r} never fires")
        if candidate.month not in cron.months:
            year, month = divmod(candidate.year * 12 + candidate.month, 12)
            candidate = candidate.replace(year=year, month=month + 1, day=1, hour=0, minute=0)
        elif not cron.day_matches(candidate.date()):
            candidate = candidate.replace(hour=0, minute=0) + timedelta(days=1)
        elif candidate.hour not in cron.hours:
            candidate = candidate.replace(minute=0) + timedelta(hours=1)
        elif candidate.minute not in cron.minutes:
            candidate += _ONE_MINUTE
        else:
            yield candidate
            candidate += _ONE_MINUTE
            give_up_year = candidate.year + _MAX_SEARCH_YEARS


def next_fire_times(
    expression: CronExpression | str, start: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` UTC fire times strictly after ``start``."""
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a non-negative integer")
    return list(islice(iter_fire_times(expression, start), count))
