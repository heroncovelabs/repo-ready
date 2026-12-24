"""Strict 5-field cron expression parser and UTC fire-time iterator.

:func:`parse_cron` turns ``"minute hour day-of-month month day-of-week"`` into a
:class:`CronExpression`.  Each field accepts ``*``, single values, ranges
(``a-b``), steps on ``*`` or a range (``*/15``, ``10-40/5``) and comma lists
of those.  Months accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT``
(case-insensitive, also inside ranges); weekday ``7`` is an alias for Sunday.
Anything else -- wrong field count, empty items, out-of-range values, reversed
ranges, zero steps, unknown names -- raises :class:`CronParseError`.

Day matching follows standard (Vixie) cron: when both day-of-month and
day-of-week are restricted (do not start with ``*``) a day matches if *either*
field matches; otherwise only the restricted field, if any, applies.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from itertools import islice

_NUMBER = re.compile(r"[0-9]+")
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
# Longest possible length of each month; February counts its leap day.
_MAX_MONTH_DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


class CronParseError(ValueError):
    """Raised for a malformed cron expression.

    ``field`` names the offending field (``None`` when the expression as a
    whole is malformed), ``value`` is the offending text and ``reason`` says
    what is wrong with it.
    """

    def __init__(self, field: str | None, value: str, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        location = f"{field} field" if field else "expression"
        super().__init__(f"{location}: {reason}: {value!r}")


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
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    _FieldSpec("dow", 0, 7, _WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron schedule; weekdays use ``0`` for Sunday."""

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return whether the schedule fires at some time on ``day``."""
        if day.month not in self.months:
            return False
        dom_match = day.day in self.days_of_month
        dow_match = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        """Return whether the schedule fires at the minute of ``moment`` (UTC)."""
        moment = as_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )

    def iter_fire_times(self, after: datetime) -> Iterator[datetime]:
        """Yield every fire time strictly after ``after``, in order, as UTC."""
        current = as_utc(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
        hours = sorted(self.hours)
        minutes = sorted(self.minutes)
        day = current.date()
        while True:
            if day.month not in self.months:
                day = _first_of_next_month(day)
                continue
            if self.matches_day(day):
                for hour in hours:
                    for minute in minutes:
                        fire = datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC)
                        if fire >= current:
                            yield fire
            day += timedelta(days=1)

    def next_fire_times(self, after: datetime, count: int) -> list[datetime]:
        """Return the next ``count`` fire times strictly after ``after``."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        return list(islice(self.iter_fire_times(after), count))


def as_utc(moment: datetime) -> datetime:
    """Return ``moment`` in UTC; naive datetimes are taken to already be UTC."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression or raise :class:`CronParseError`."""
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise CronParseError(None, expression, f"expected 5 fields, got {len(parts)}")
    minutes, hours, days_of_month, months, days_of_week = (
        _parse_field(text, spec) for text, spec in zip(parts, _FIELDS)
    )
    cron = CronExpression(
        source=expression,
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=days_of_week,
        dom_restricted=not parts[2].startswith("*"),
        dow_restricted=not parts[4].startswith("*"),
    )
    if cron.dom_restricted and not cron.dow_restricted:
        # Without a weekday alternative, the schedule must name a day that
        # exists in at least one selected month or it would never fire.
        first_day = min(days_of_month)
        if all(first_day > _MAX_MONTH_DAYS[month - 1] for month in months):
            raise CronParseError("dom", parts[2], "day never occurs in the selected months")
    return cron


def _parse_field(text: str, spec: _FieldSpec) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronParseError(spec.name, text, "empty list item")
        base, has_step, step_text = item.partition("/")
        step = 1
        if has_step:
            if not _NUMBER.fullmatch(step_text):
                raise CronParseError(spec.name, item, "step must be a number")
            step = int(step_text)
            if step == 0:
                raise CronParseError(spec.name, item, "step must be positive")
            if base != "*" and "-" not in base:
                raise CronParseError(spec.name, item, "step requires '*' or a range")
        if base == "*":
            low, high = spec.low, spec.high
        elif "-" in base:
            start_text, _, end_text = base.partition("-")
            low = _parse_value(start_text, spec, item)
            high = _parse_value(end_text, spec, item)
            if low > high:
                raise CronParseError(spec.name, item, "range start exceeds range end")
        else:
            low = high = _parse_value(base, spec, item)
        values.update(range(low, high + 1, step))
    if spec.name == "dow" and 7 in values:
        values.discard(7)
        values.add(0)
    return frozenset(values)


def _parse_value(token: str, spec: _FieldSpec, item: str) -> int:
    if _NUMBER.fullmatch(token):
        value = int(token)
    elif token.upper() in spec.names:
        return spec.names[token.upper()]
    else:
        raise CronParseError(spec.name, item, f"invalid value {token!r}")
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            spec.name, item, f"value {value} outside {spec.low}-{spec.high}"
        )
    return value


def _first_of_next_month(day: date) -> date:
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)
