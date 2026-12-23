"""Strict 5-field cron expression parser and deterministic fire-time iterator.

``parse_cron`` accepts the classic ``minute hour day-of-month month day-of-week``
format.  Every field supports ``*``, single values, ``a-b`` ranges, ``/n``
steps (on ``*``, a range, or a single start value meaning "start to maximum")
and comma-separated lists.  Months accept ``JAN``-``DEC`` and weekdays accept
``SUN``-``SAT`` (case-insensitive); weekday ``7`` is an alias for Sunday (``0``).
Anything else raises :class:`CronParseError`, which carries the offending
field, its text and a reason.

Day matching follows the standard (Vixie) cron rule: when both day-of-month and
day-of-week are restricted (neither starts with ``*``) a day matches if *either*
field matches; otherwise both must match.

``iter_fire_times`` and ``next_fire_times`` walk forward over UTC datetimes at
minute resolution.  Naive datetimes are treated as UTC and aware datetimes are
converted to UTC; month lengths and leap years come from :mod:`datetime`.
"""

from __future__ import annotations

import re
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

# The Gregorian calendar repeats (weekdays included) every 400 years, so an
# expression that has not fired within that span never will.
SEARCH_YEARS = 400

_NUMBER = re.compile(r"[0-9]+")
_ONE_MINUTE = timedelta(minutes=1)


class CronParseError(ValueError):
    """Structured cron syntax error naming the field, its text and the reason."""

    def __init__(self, field: str, text: str, reason: str) -> None:
        super().__init__(f"{field}: {reason} (got {text!r})")
        self.field = field
        self.text = text
        self.reason = reason


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    minimum: int
    maximum: int
    names: dict[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day_of_month", 1, 31, {}),
    _FieldSpec("month", 1, 12, MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 7, WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression as sets of allowed values per field."""

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def day_matches(self, day: date) -> bool:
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
            and moment.month in self.months
            and self.day_matches(moment.date())
        )


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression or raise :class:`CronParseError`."""
    if not isinstance(expression, str):
        raise CronParseError("expression", repr(expression), "expression must be a string")
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise CronParseError(
            "expression", expression, f"expected {len(_FIELDS)} fields, found {len(parts)}"
        )
    minutes, hours, doms, months, dows = (
        _parse_field(spec, text) for spec, text in zip(_FIELDS, parts)
    )
    if 7 in dows:
        dows = (dows - {7}) | {0}
    return CronExpression(
        source=expression,
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=dows,
        dom_restricted=not parts[2].startswith("*"),
        dow_restricted=not parts[4].startswith("*"),
    )


def _parse_field(spec: _FieldSpec, text: str) -> frozenset[int]:
    values: set[int] = set()
    for element in text.split(","):
        if not element:
            raise CronParseError(spec.name, text, "empty list element")
        values.update(_parse_element(spec, element))
    return frozenset(values)


def _parse_element(spec: _FieldSpec, element: str) -> range:
    base, has_step, step_text = element.partition("/")
    step = 1
    if has_step:
        if not _NUMBER.fullmatch(step_text):
            raise CronParseError(spec.name, element, "step must be a positive integer")
        step = int(step_text)
        if step == 0:
            raise CronParseError(spec.name, element, "step must not be zero")
    if base == "*":
        low, high = spec.minimum, spec.maximum
    elif "-" in base:
        low_text, _, high_text = base.partition("-")
        low = _parse_value(spec, low_text, element)
        high = _parse_value(spec, high_text, element)
        if low > high:
            raise CronParseError(spec.name, element, f"range start {low} exceeds end {high}")
    else:
        low = _parse_value(spec, base, element)
        high = spec.maximum if has_step else low
    return range(low, high + 1, step)


def _parse_value(spec: _FieldSpec, text: str, element: str) -> int:
    if _NUMBER.fullmatch(text):
        value = int(text)
    elif text.upper() in spec.names:
        value = spec.names[text.upper()]
    else:
        raise CronParseError(spec.name, element, f"malformed value {text!r}")
    if not spec.minimum <= value <= spec.maximum:
        raise CronParseError(
            spec.name, element, f"value {value} outside {spec.minimum}-{spec.maximum}"
        )
    return value


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` in UTC, treating naive datetimes as already UTC."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def iter_fire_times(
    expression: str | CronExpression,
    start: datetime,
    *,
    inclusive: bool = False,
    until: datetime | None = None,
) -> Iterator[datetime]:
    """Yield UTC fire times after ``start`` (or at it, if ``inclusive``).

    Iteration stops before ``until`` when given; otherwise it is unbounded and
    raises ``ValueError`` if the expression can never fire again.
    """
    cron = expression if isinstance(expression, CronExpression) else parse_cron(expression)
    start = to_utc(start)
    candidate = start.replace(second=0, microsecond=0)
    if not (inclusive and candidate == start):
        candidate += _ONE_MINUTE
    end = to_utc(until) if until is not None else None
    while True:
        limit = end or datetime(candidate.year + SEARCH_YEARS + 1, 1, 1, tzinfo=timezone.utc)
        match = _next_match(cron, candidate, limit)
        if match is None:
            if end is None:
                raise ValueError(f"cron expression {cron.source!r} never fires")
            return
        yield match
        candidate = match + _ONE_MINUTE


def next_fire_times(
    expression: str | CronExpression, start: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` UTC fire times strictly after ``start``."""
    if count < 0:
        raise ValueError("count must be non-negative")
    return list(islice(iter_fire_times(expression, start), count))


def _next_match(cron: CronExpression, candidate: datetime, limit: datetime) -> datetime | None:
    while candidate < limit:
        if candidate.month not in cron.months:
            year, month = divmod(candidate.year * 12 + candidate.month, 12)
            candidate = candidate.replace(year=year, month=month + 1, day=1, hour=0, minute=0)
        elif not cron.day_matches(candidate.date()):
            candidate = (candidate + timedelta(days=1)).replace(hour=0, minute=0)
        elif candidate.hour not in cron.hours:
            candidate = (candidate + timedelta(hours=1)).replace(minute=0)
        elif candidate.minute not in cron.minutes:
            candidate += _ONE_MINUTE
        else:
            return candidate
    return None
