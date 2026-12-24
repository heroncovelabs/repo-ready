"""Strict 5-field cron expression parser and UTC fire-time iterator.

:func:`parse_cron` accepts the classic ``minute hour day-of-month month
day-of-week`` layout.  Each field is a comma-separated list of items, where an
item is ``*``, ``*/step``, a single value, ``start-end`` or ``start-end/step``.
Months accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT`` (case-insensitive);
weekday ``7`` is an alias for Sunday.  Anything else raises
:class:`CronParseError`, which carries a machine-readable ``code`` plus the
offending field and token.

Day matching follows Vixie cron: when both the day-of-month and day-of-week
fields are restricted (do not start with ``*``) a day matches if *either*
matches; otherwise both must match.  Expressions whose day-of-month can never
occur in the selected months (``0 0 30 2 *``) are rejected at parse time, so
fire-time iteration always makes progress.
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
# Longest possible length of each month, counting February in leap years.
_MAX_MONTH_DAYS = {1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}


class CronParseError(ValueError):
    """Raised for a malformed cron expression.

    ``code`` is one of ``field_count``, ``malformed``, ``out_of_range``,
    ``invalid_range``, ``zero_step`` or ``impossible_date``.
    """

    def __init__(
        self,
        expression: str,
        code: str,
        reason: str,
        field: str | None = None,
        token: str | None = None,
    ) -> None:
        self.expression = expression
        self.code = code
        self.reason = reason
        self.field = field
        self.token = token
        location = f" in {field} field" if field else ""
        detail = f" (token {token!r})" if token is not None else ""
        super().__init__(f"invalid cron expression {expression!r}{location}: {reason}{detail}")


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    max_literal: int
    names: Mapping[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, 59, {}),
    _FieldSpec("hour", 0, 23, 23, {}),
    _FieldSpec("day_of_month", 1, 31, 31, {}),
    _FieldSpec("month", 1, 12, 12, _MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 6, 7, _WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; weekdays use ``0`` for Sunday."""

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    day_of_month_restricted: bool
    day_of_week_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return whether the schedule fires at some time on ``day``."""
        if day.month not in self.months:
            return False
        dom_match = day.day in self.days_of_month
        dow_match = (day.weekday() + 1) % 7 in self.days_of_week
        if self.day_of_month_restricted and self.day_of_week_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        """Return whether the schedule fires at ``moment``'s UTC minute."""
        moment = _to_utc(moment)
        return (
            self.matches_day(moment.date())
            and moment.hour in self.hours
            and moment.minute in self.minutes
        )

    def iter_fire_times(self, after: datetime, *, inclusive: bool = False) -> Iterator[datetime]:
        """Yield UTC fire times after ``after`` in ascending order.

        With ``inclusive=True`` a fire time equal to ``after`` is yielded too.
        """
        moment = _to_utc(after)
        earliest = moment.replace(second=0, microsecond=0)
        if not (inclusive and earliest == moment):
            earliest += timedelta(minutes=1)
        hours = sorted(self.hours)
        minutes = sorted(self.minutes)
        day = earliest.date()
        while True:
            if self.matches_day(day):
                for hour in hours:
                    for minute in minutes:
                        fire = datetime(day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc)
                        if fire >= earliest:
                            yield fire
            if day == date.max:
                return
            day += timedelta(days=1)

    def next_fire_times(self, after: datetime, count: int, *, inclusive: bool = False) -> list[datetime]:
        """Return the next ``count`` UTC fire times after ``after``."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        return list(islice(self.iter_fire_times(after, inclusive=inclusive), count))


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression, raising :class:`CronParseError`."""
    fields = expression.split()
    if len(fields) != len(_FIELDS):
        raise CronParseError(
            expression, "field_count", f"expected {len(_FIELDS)} fields, got {len(fields)}"
        )
    minutes, hours, days_of_month, months, days_of_week = (
        _parse_field(text, spec, expression) for text, spec in zip(fields, _FIELDS)
    )
    parsed = CronExpression(
        source=expression,
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=days_of_week,
        day_of_month_restricted=not fields[2].startswith("*"),
        day_of_week_restricted=not fields[4].startswith("*"),
    )
    _check_date_possible(parsed)
    return parsed


def _parse_field(text: str, spec: _FieldSpec, expression: str) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        values.update(_parse_item(item, spec, expression))
    if spec.max_literal > spec.high:
        # Weekday 7 is Sunday.
        values = {value % (spec.high + 1) for value in values}
    return frozenset(values)


def _parse_item(item: str, spec: _FieldSpec, expression: str) -> range:
    base, has_step, step_text = item.partition("/")
    step = 1
    if has_step:
        step = _parse_number(step_text, spec, expression, item)
        if step == 0:
            raise CronParseError(expression, "zero_step", "step must be at least 1", spec.name, item)
    if base == "*":
        start, end = spec.low, spec.high
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        start = _parse_value(start_text, spec, expression, item)
        end = _parse_value(end_text, spec, expression, item)
        if start > end:
            raise CronParseError(
                expression, "invalid_range", f"range start {start} exceeds end {end}", spec.name, item
            )
    else:
        if has_step:
            raise CronParseError(
                expression, "malformed", "a step needs '*' or a range before it", spec.name, item
            )
        start = end = _parse_value(base, spec, expression, item)
    return range(start, end + 1, step)


def _parse_value(text: str, spec: _FieldSpec, expression: str, item: str) -> int:
    named = spec.names.get(text.upper())
    if named is not None:
        return named
    value = _parse_number(text, spec, expression, item)
    if not spec.low <= value <= spec.max_literal:
        raise CronParseError(
            expression,
            "out_of_range",
            f"value {value} outside {spec.low}-{spec.max_literal}",
            spec.name,
            item,
        )
    return value


def _parse_number(text: str, spec: _FieldSpec, expression: str, item: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise CronParseError(expression, "malformed", f"expected a number, got {text!r}", spec.name, item)
    return int(text)


def _check_date_possible(parsed: CronExpression) -> None:
    if parsed.day_of_week_restricted:
        return
    if any(day <= _MAX_MONTH_DAYS[month] for month in parsed.months for day in parsed.days_of_month):
        return
    raise CronParseError(
        parsed.source,
        "impossible_date",
        "no selected day of month occurs in any selected month",
        "day_of_month",
    )


def _to_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return moment.astimezone(timezone.utc)
