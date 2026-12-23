"""Parse standard 5-field cron expressions and compute next matching UTC runs.

An expression has five whitespace-separated fields::

    minute(0-59) hour(0-23) day-of-month(1-31) month(1-12 or jan-dec) day-of-week(0-7 or sun-sat)

Each field accepts ``*``, single values, ``a-b`` ranges, ``*/n`` and ``a-b/n``
steps, and comma-separated lists of these.  Day-of-week ``7`` is Sunday, like
``0``.  When both day-of-month and day-of-week are restricted (do not start
with ``*``), a day matches if either field matches, as in Vixie cron.

``next_run`` returns the first whole minute strictly after the given instant,
as an aware UTC ``datetime``.  Naive datetimes are interpreted as UTC.  The
computation is pure and deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronExpression",
    "CronNoMatchError",
    "CronParseError",
    "next_run",
    "parse_cron",
]

# Longest gap between matching days: Feb 29 falling on a given weekday recurs
# at most every 400 years, so this bounds the search for any valid expression.
_SEARCH_DAYS = 400 * 365 + 97

_DIGITS = re.compile(r"[0-9]+")
_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
        start=1,
    )
}
_DOW_NAMES = {
    name: index
    for index, name in enumerate(["sun", "mon", "tue", "wed", "thu", "fri", "sat"])
}


class CronParseError(ValueError):
    """Raised when a cron expression is malformed or out of range."""


class CronNoMatchError(ValueError):
    """Raised when an expression never matches within the search horizon."""


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int] | None = None


_MINUTE = _FieldSpec("minute", 0, 59)
_HOUR = _FieldSpec("hour", 0, 23)
_DAY_OF_MONTH = _FieldSpec("day-of-month", 1, 31)
_MONTH = _FieldSpec("month", 1, 12, _MONTH_NAMES)
_DAY_OF_WEEK = _FieldSpec("day-of-week", 0, 7, _DOW_NAMES)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression with the allowed values of each field."""

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    day_of_month_restricted: bool
    day_of_week_restricted: bool

    def matches_day(self, day: datetime) -> bool:
        """Return True if the calendar date of ``day`` satisfies the day fields."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        cron_dow = (day.weekday() + 1) % 7  # Monday=1 ... Saturday=6, Sunday=0
        dow_ok = cron_dow in self.days_of_week
        if self.day_of_month_restricted and self.day_of_week_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


def _parse_value(token: str, spec: _FieldSpec) -> int:
    lowered = token.lower()
    if spec.names is not None and lowered in spec.names:
        return spec.names[lowered]
    if not _DIGITS.fullmatch(token):
        raise CronParseError(f"invalid {spec.name} value: {token!r}")
    value = int(token)
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            f"{spec.name} value {value} is outside {spec.low}-{spec.high}"
        )
    return value


def _parse_field(text: str, spec: _FieldSpec) -> tuple[int, ...]:
    if not text:
        raise CronParseError(f"empty {spec.name} field")
    values: set[int] = set()
    for part in text.split(","):
        if not part:
            raise CronParseError(f"empty list item in {spec.name} field")
        base, separator, step_text = part.partition("/")
        step = 1
        if separator:
            if not _DIGITS.fullmatch(step_text):
                raise CronParseError(f"invalid {spec.name} step: {step_text!r}")
            step = int(step_text)
            if step < 1:
                raise CronParseError(f"{spec.name} step must be at least 1")
        if base == "*":
            low, high = spec.low, spec.high
        elif "-" in base:
            start_text, _, end_text = base.partition("-")
            low = _parse_value(start_text, spec)
            high = _parse_value(end_text, spec)
            if low > high:
                raise CronParseError(f"{spec.name} range {base!r} is descending")
        else:
            low = _parse_value(base, spec)
            high = spec.high if separator else low
        values.update(range(low, high + 1, step))
    if spec is _DAY_OF_WEEK and 7 in values:
        values.discard(7)
        values.add(0)
    return tuple(sorted(values))


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression.

    Raises ``CronParseError`` for non-string input, a wrong field count, or any
    malformed or out-of-range field.
    """
    if not isinstance(expression, str):
        raise CronParseError("cron expression must be a string")
    fields = expression.split()
    if len(fields) != 5:
        raise CronParseError(f"cron expression must have 5 fields, got {len(fields)}")
    minute, hour, dom, month, dow = fields
    return CronExpression(
        minutes=_parse_field(minute, _MINUTE),
        hours=_parse_field(hour, _HOUR),
        days_of_month=_parse_field(dom, _DAY_OF_MONTH),
        months=_parse_field(month, _MONTH),
        days_of_week=_parse_field(dow, _DAY_OF_WEEK),
        day_of_month_restricted=not dom.startswith("*"),
        day_of_week_restricted=not dow.startswith("*"),
    )


def _to_utc(instant: datetime) -> datetime:
    if not isinstance(instant, datetime):
        raise TypeError("after must be a datetime")
    if instant.tzinfo is None:
        return instant.replace(tzinfo=timezone.utc)
    return instant.astimezone(timezone.utc)


def next_run(expression: str | CronExpression, after: datetime) -> datetime:
    """Return the first aware UTC minute strictly after ``after`` that matches.

    ``expression`` may be a cron string or an already parsed ``CronExpression``.
    Raises ``CronParseError`` for an invalid expression, ``TypeError`` if
    ``after`` is not a datetime, and ``CronNoMatchError`` if no run exists
    (for example ``0 0 30 2 *``).
    """
    parsed = expression if isinstance(expression, CronExpression) else parse_cron(expression)
    start = _to_utc(after)
    try:
        candidate = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
    except OverflowError as exc:
        raise CronNoMatchError("no run after the maximum representable datetime") from exc
    start_day = candidate.date()
    for offset in range(_SEARCH_DAYS):
        try:
            day = start_day + timedelta(days=offset)
        except OverflowError:
            break
        if not parsed.matches_day(datetime(day.year, day.month, day.day)):
            continue
        for hour in parsed.hours:
            for minute in parsed.minutes:
                if offset == 0 and (hour, minute) < (candidate.hour, candidate.minute):
                    continue
                return datetime(
                    day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc
                )
    raise CronNoMatchError("cron expression has no run within the search horizon")
