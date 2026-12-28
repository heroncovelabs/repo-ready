"""Deterministic next-fire computation for standard 5-field cron expressions.

Variant d28b-069.  An expression has five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field accepts ``*``, single values, ranges (``a-b``), steps (``*/n``,
``a-b/n``, ``a/n``) and comma-separated lists of those.  Months accept
``JAN``-``DEC`` and days of week accept ``SUN``-``SAT`` (case-insensitive).
Macros such as ``@daily`` and non-standard tokens (``L``, ``W``, ``#``, ``?``)
are rejected.

Day matching follows the classic Vixie cron rule: when both day-of-month and
day-of-week are restricted (their field does not start with ``*``), a day
matches if *either* field matches; otherwise both must match.

All computations are performed in UTC.  Input datetimes must be timezone-aware
and results are timezone-aware UTC datetimes truncated to the minute.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronError",
    "CronExpression",
    "MAX_COUNT",
    "MAX_SEARCH_YEARS",
    "next_fire",
    "next_fires",
    "parse_cron",
]

# Feb 29 can be up to eight years apart (e.g. 2096 -> 2104), so any
# satisfiable expression fires within this many years of the start.
MAX_SEARCH_YEARS = 8
MAX_COUNT = 10_000

_NUMBER_RE = re.compile(r"[0-9]+|[A-Za-z]{3}")
_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN",
         "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_DOW_NAMES = {
    name: index
    for index, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}


class CronError(ValueError):
    """Raised when a cron expression or its arguments are invalid."""


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day-of-month", 1, 31, {}),
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    _FieldSpec("day-of-week", 0, 7, _DOW_NAMES),
)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression with each field expanded to sorted values.

    ``days_of_week`` uses 0 for Sunday through 6 for Saturday (7 is folded
    into 0).
    """

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, moment: datetime) -> bool:
        """Return whether the calendar day of ``moment`` satisfies the expression."""
        dom_ok = moment.day in self.days_of_month
        dow_ok = (moment.isoweekday() % 7) in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Return whether ``moment`` (minute precision) satisfies the expression."""
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and moment.month in self.months
            and self.matches_day(moment)
        )


def _parse_value(token: str, spec: _FieldSpec) -> int:
    if not _NUMBER_RE.fullmatch(token):
        raise CronError(f"invalid {spec.name} value {token!r}")
    if token.isalpha():
        value = spec.names.get(token.upper())
        if value is None:
            raise CronError(f"unknown {spec.name} name {token!r}")
        return value
    value = int(token)
    if not spec.low <= value <= spec.high:
        raise CronError(
            f"{spec.name} value {value} out of range {spec.low}-{spec.high}"
        )
    return value


def _parse_item(item: str, spec: _FieldSpec) -> set[int]:
    if not item:
        raise CronError(f"empty list item in {spec.name} field")
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not step_text.isascii() or not step_text.isdigit():
            raise CronError(f"invalid {spec.name} step {step_text!r}")
        step = int(step_text)
        if not 1 <= step <= spec.high - spec.low + 1:
            raise CronError(f"{spec.name} step {step} out of range")
    if base == "*":
        start, end = spec.low, spec.high
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        start = _parse_value(start_text, spec)
        end = _parse_value(end_text, spec)
        if start > end:
            raise CronError(f"{spec.name} range {base!r} is reversed")
    else:
        start = _parse_value(base, spec)
        end = spec.high if slash else start
    return set(range(start, end + 1, step))


def _parse_field(text: str, spec: _FieldSpec) -> tuple[int, ...]:
    values: set[int] = set()
    for item in text.split(","):
        values |= _parse_item(item, spec)
    if spec is _FIELDS[4] and 7 in values:
        values.discard(7)
        values.add(0)
    return tuple(sorted(values))


def parse_cron(expression: str) -> CronExpression:
    """Parse a standard 5-field cron expression.

    Raises :class:`TypeError` for non-string input and :class:`CronError` for
    malformed expressions.
    """
    if not isinstance(expression, str):
        raise TypeError(f"expression must be str, not {type(expression).__name__}")
    fields = expression.split()
    if not fields:
        raise CronError("cron expression is empty")
    if len(fields) != len(_FIELDS):
        raise CronError(f"expected 5 fields, got {len(fields)}")
    minutes, hours, doms, months, dows = (
        _parse_field(text, spec) for text, spec in zip(fields, _FIELDS)
    )
    return CronExpression(
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=dows,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _coerce(expression: str | CronExpression) -> CronExpression:
    if isinstance(expression, CronExpression):
        return expression
    return parse_cron(expression)


def _to_utc(after: datetime) -> datetime:
    if not isinstance(after, datetime):
        raise TypeError(f"after must be datetime, not {type(after).__name__}")
    if after.tzinfo is None or after.utcoffset() is None:
        raise CronError("after must be timezone-aware")
    return after.astimezone(timezone.utc)


def _start_of_next_month(year: int, month: int) -> datetime:
    if month == 12:
        return datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    return datetime(year, month + 1, 1, tzinfo=timezone.utc)


def _next_from(cron: CronExpression, start: datetime) -> datetime:
    """Return the first matching minute at or after ``start`` (UTC, minute-aligned)."""
    limit_year = start.year + MAX_SEARCH_YEARS
    candidate = start
    try:
        while candidate.year <= limit_year:
            if candidate.month not in cron.months:
                candidate = _start_of_next_month(candidate.year, candidate.month)
            elif not cron.matches_day(candidate):
                candidate = candidate.replace(hour=0, minute=0) + timedelta(days=1)
            elif candidate.hour not in cron.hours:
                candidate = candidate.replace(minute=0) + timedelta(hours=1)
            elif candidate.minute not in cron.minutes:
                candidate += timedelta(minutes=1)
            else:
                return candidate
    except OverflowError:
        pass
    raise CronError("cron expression has no fire time in the search window")


def next_fire(expression: str | CronExpression, after: datetime) -> datetime:
    """Return the first fire time strictly after ``after`` as an aware UTC datetime."""
    cron = _coerce(expression)
    start = _to_utc(after).replace(second=0, microsecond=0)
    try:
        start += timedelta(minutes=1)
    except OverflowError:
        raise CronError("after is too close to datetime.max") from None
    return _next_from(cron, start)


def next_fires(
    expression: str | CronExpression, after: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` fire times strictly after ``after``, ascending."""
    if not isinstance(count, int) or isinstance(count, bool):
        raise TypeError(f"count must be int, not {type(count).__name__}")
    if not 0 <= count <= MAX_COUNT:
        raise CronError(f"count must be between 0 and {MAX_COUNT}")
    cron = _coerce(expression)
    results: list[datetime] = []
    current = _to_utc(after)
    for _ in range(count):
        current = next_fire(cron, current)
        results.append(current)
    return results
