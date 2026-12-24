"""Strict 5-field cron expression parser and UTC fire-time iterator.

:func:`parse_cron` accepts exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items, and each item is ``*``, a
value, or a ``low-high`` range, optionally followed by ``/step``.  A bare
value with a step (``5/15``) runs from that value to the end of the field.
Months accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT`` (case-insensitive)
anywhere a number is allowed.  Anything else raises :class:`CronParseError`,
which records the offending field, token and reason.

Day matching follows the standard (Vixie) cron rule: when both day-of-month
and day-of-week are restricted (do not start with ``*``) a day matches if
*either* field matches; otherwise both must match.

:meth:`CronExpression.iter_fire_times` yields matching minutes strictly after
a given instant as timezone-aware UTC datetimes; naive inputs are taken to be
UTC.  :func:`next_fire_times` collects the next ``n`` of them.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

# A schedule that has not fired for this many years never will: Feb 29 is the
# rarest day and recurs at most eight years apart (e.g. 2096 -> 2104).
_SEARCH_YEARS = 9
_NUMBER = re.compile(r"[0-9]+")

_MONTH_NAMES = {
    name.upper(): index for index, name in enumerate(calendar.month_abbr) if name
}
_WEEKDAY_NAMES = {
    "SUN": 0, "MON": 1, "TUE": 2, "WED": 3, "THU": 4, "FRI": 5, "SAT": 6,
}


class CronParseError(ValueError):
    """Raised for malformed cron expressions.

    ``field`` is the name of the offending field (``None`` when the expression
    as a whole is malformed), ``token`` the offending text and ``reason`` a
    short description of the problem.
    """

    def __init__(self, reason: str, *, field: str | None = None, token: str = "") -> None:
        self.reason = reason
        self.field = field
        self.token = token
        location = f"{field} field {token!r}: " if field else ""
        super().__init__(f"{location}{reason}")


class CronScheduleError(ValueError):
    """Raised when a well-formed expression can never fire (e.g. ``0 0 30 2 *``)."""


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
    """A parsed cron expression; build it with :func:`parse_cron`."""

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Whether ``day`` is a firing day, applying the dom/dow union rule."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = day.isoweekday() % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Whether the minute containing ``moment`` (in UTC) is a fire time."""
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )

    def iter_fire_times(self, after: datetime) -> Iterator[datetime]:
        """Yield fire times strictly after ``after``, in ascending order.

        Raises :class:`CronScheduleError` if no further fire time exists within
        the search horizon; iteration simply stops at the end of year 9999.
        """
        first = to_utc(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
        hours = sorted(self.hours)
        minutes = sorted(self.minutes)
        for day in self._iter_days(first.date()):
            for hour in hours:
                for minute in minutes:
                    fire = datetime(day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc)
                    if fire >= first:
                        yield fire

    def _iter_days(self, start: date) -> Iterator[date]:
        year, month, first_day = start.year, start.month, start.day
        horizon = year + _SEARCH_YEARS
        while year < horizon:
            if month in self.months:
                for day_number in range(first_day, calendar.monthrange(year, month)[1] + 1):
                    day = date(year, month, day_number)
                    if self.matches_day(day):
                        horizon = year + _SEARCH_YEARS
                        yield day
            first_day = 1
            month += 1
            if month > 12:
                month = 1
                year += 1
                if year > date.max.year:
                    return
        raise CronScheduleError(
            f"cron expression {self.source!r} has no fire time within {_SEARCH_YEARS} years"
        )


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime; naive values are taken as UTC."""
    if moment.tzinfo is None or moment.utcoffset() is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression, raising :class:`CronParseError` if invalid."""
    if not isinstance(expression, str):
        raise CronParseError("expression must be a string")
    fields = expression.split()
    if len(fields) != len(_FIELDS):
        raise CronParseError(
            f"expected {len(_FIELDS)} fields, got {len(fields)}", token=expression
        )
    minutes, hours, doms, months, dows = (
        _parse_field(text, spec) for text, spec in zip(fields, _FIELDS)
    )
    return CronExpression(
        source=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=frozenset(value % 7 for value in dows),
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def next_fire_times(expression: str | CronExpression, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` fire times strictly after ``after`` (UTC)."""
    if count < 0:
        raise ValueError("count must be non-negative")
    cron = parse_cron(expression) if isinstance(expression, str) else expression
    fire_times = []
    for fire in cron.iter_fire_times(after):
        if len(fire_times) == count:
            break
        fire_times.append(fire)
    return fire_times


def _parse_field(text: str, spec: _FieldSpec) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        values.update(_parse_item(item, spec))
    return frozenset(values)


def _parse_item(item: str, spec: _FieldSpec) -> range:
    if not item:
        raise CronParseError("empty list item", field=spec.name, token=item)
    base, has_step, step_text = item.partition("/")
    step = 1
    if has_step:
        if not _NUMBER.fullmatch(step_text):
            raise CronParseError("step must be a positive integer", field=spec.name, token=item)
        step = int(step_text)
        if step == 0:
            raise CronParseError("step must not be zero", field=spec.name, token=item)
    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        low_text, _, high_text = base.partition("-")
        low = _parse_value(low_text, item, spec)
        high = _parse_value(high_text, item, spec)
        if low > high:
            raise CronParseError(
                f"range start {low} is greater than end {high}", field=spec.name, token=item
            )
    else:
        low = _parse_value(base, item, spec)
        high = spec.high if has_step else low
    return range(low, high + 1, step)


def _parse_value(text: str, item: str, spec: _FieldSpec) -> int:
    named = spec.names.get(text.upper())
    if named is not None:
        return named
    if not _NUMBER.fullmatch(text):
        raise CronParseError(f"invalid value {text!r}", field=spec.name, token=item)
    value = int(text)
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            f"value {value} is outside {spec.low}-{spec.high}", field=spec.name, token=item
        )
    return value
