"""Strict 5-field cron expression parser and fire-time iterator (stdlib only).

``parse_cron`` accepts ``minute hour day-of-month month day-of-week`` and
supports ``*``, single values, ranges (``a-b``), steps (``*/n``, ``a-b/n`` and
``a/n``, which runs from ``a`` to the field maximum), comma-separated lists,
and case-insensitive month (``JAN``-``DEC``) and weekday (``SUN``-``SAT``)
names. Day-of-week ``7`` is an alias for Sunday (``0``).

Anything else is rejected with a ``CronParseError`` that names the offending
field, its text and the reason, so callers can report problems precisely.

Day matching follows the standard Vixie cron rule: when both day-of-month and
day-of-week are restricted (neither starts with ``*``), a day matches if
*either* field matches; otherwise both must match, which reduces to the
restricted one.

``CronSchedule.iter_fire_times`` yields fire times strictly after a start
instant as timezone-aware UTC datetimes, in order and deterministically.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import islice

MONTH_NAMES = {
    name.upper(): index for index, name in enumerate(calendar.month_abbr) if name
}
WEEKDAY_NAMES = {
    "SUN": 0, "MON": 1, "TUE": 2, "WED": 3, "THU": 4, "FRI": 5, "SAT": 6,
}

# Longest number of days each month can have (February in a leap year).
_MAX_MONTH_DAYS = {month: calendar.monthrange(2000, month)[1] for month in range(1, 13)}

# Safety bound for the search; any satisfiable schedule fires within 8 years.
_SEARCH_YEARS = 400


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


FIELD_SPECS: tuple[_FieldSpec, ...] = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day_of_month", 1, 31, {}),
    _FieldSpec("month", 1, 12, MONTH_NAMES),
    # 7 is accepted as an alias for Sunday and folded to 0 after parsing.
    _FieldSpec("day_of_week", 0, 7, WEEKDAY_NAMES),
)


class CronParseError(ValueError):
    """A cron expression (or one of its fields) is invalid."""

    def __init__(self, field: str, value: str, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(f"invalid {field} {value!r}: {reason}")

    def to_dict(self) -> dict[str, str]:
        return {"field": self.field, "value": self.value, "reason": self.reason}


@dataclass(frozen=True)
class CronSchedule:
    expression: str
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
        dom_match = day.day in self.days_of_month
        dow_match = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        moment = _as_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )

    def iter_fire_times(self, start: datetime) -> Iterator[datetime]:
        """Yield UTC fire times strictly after ``start``, in ascending order."""
        start = _as_utc(start)
        first = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
        hours = sorted(self.hours)
        minutes = sorted(self.minutes)
        day = first.date()
        limit = date(day.year + _SEARCH_YEARS, 1, 1)
        while day < limit:
            if day.month not in self.months:
                day = _first_of_next_month(day)
                continue
            if self.matches_day(day):
                on_first_day = day == first.date()
                for hour in hours:
                    if on_first_day and hour < first.hour:
                        continue
                    for minute in minutes:
                        if on_first_day and hour == first.hour and minute < first.minute:
                            continue
                        yield datetime(
                            day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc
                        )
            day += timedelta(days=1)

    def next_fire_times(self, start: datetime, count: int) -> list[datetime]:
        """Return the next ``count`` fire times strictly after ``start``."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        return list(islice(self.iter_fire_times(start), count))


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression into a ``CronSchedule``."""
    if not isinstance(expression, str):
        raise CronParseError("expression", repr(expression), "expected a string")
    fields = expression.split()
    if len(fields) != len(FIELD_SPECS):
        raise CronParseError(
            "expression", expression, f"expected 5 fields, got {len(fields)}"
        )
    minutes, hours, doms, months, dows = (
        _parse_field(text, spec) for text, spec in zip(fields, FIELD_SPECS)
    )
    dows = frozenset(0 if value == 7 else value for value in dows)
    dom_restricted = not fields[2].startswith("*")
    dow_restricted = not fields[4].startswith("*")
    if dom_restricted and not dow_restricted and not any(
        day <= _MAX_MONTH_DAYS[month] for day in doms for month in months
    ):
        raise CronParseError(
            "day_of_month", fields[2], f"never occurs in month(s) {fields[3]}"
        )
    return CronSchedule(
        expression=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=dows,
        dom_restricted=dom_restricted,
        dow_restricted=dow_restricted,
    )


def _parse_field(text: str, spec: _FieldSpec) -> frozenset[int]:
    values: set[int] = set()
    for term in text.split(","):
        if not term:
            raise CronParseError(spec.name, text, "empty list element")
        values.update(_parse_term(term, spec))
    return frozenset(values)


def _parse_term(term: str, spec: _FieldSpec) -> range:
    base, slash, step_text = term.partition("/")
    step = 1
    if slash:
        step = _parse_number(step_text, spec, term, "step")
        if step == 0:
            raise CronParseError(spec.name, term, "step must be greater than zero")

    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        low = _parse_value(start_text, spec, term)
        high = _parse_value(end_text, spec, term)
        if low > high:
            raise CronParseError(
                spec.name, term, f"range start {low} is greater than end {high}"
            )
    else:
        low = _parse_value(base, spec, term)
        # ``a/n`` runs from ``a`` to the field maximum, as in Vixie cron.
        high = spec.high if slash else low
    return range(low, high + 1, step)


def _parse_value(text: str, spec: _FieldSpec, term: str) -> int:
    named = spec.names.get(text.upper())
    if named is not None:
        return named
    value = _parse_number(text, spec, term, "value")
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            spec.name, term, f"{value} is outside {spec.low}-{spec.high}"
        )
    return value


def _parse_number(text: str, spec: _FieldSpec, term: str, kind: str) -> int:
    if not text.isascii() or not text.isdigit():
        raise CronParseError(spec.name, term, f"malformed {kind} {text!r}")
    return int(text)


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return moment.astimezone(timezone.utc)


def _first_of_next_month(day: date) -> date:
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)
