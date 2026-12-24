"""Strict 5-field cron expression parser and UTC fire-time iterator.

``parse_cron`` accepts the classic Vixie-cron field layout::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma separated list of items, where an item is ``*``, a
single value, a range ``a-b``, or a stepped ``*/n`` / ``a-b/n``.  Months
accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT`` (case-insensitive), both
as single values and as range endpoints.  Anything else -- macros such as
``@daily``, a step on a single value, reversed or out-of-bounds ranges, zero
steps, empty list items -- raises :class:`CronParseError`, which carries the
offending field, token and reason.

``iter_fire_times`` / ``next_fire_times`` walk forward over timezone-aware
UTC datetimes.  Day matching follows the standard cron rule: when both the
day-of-month and day-of-week fields are restricted (do not start with ``*``)
a day matches if *either* field matches; otherwise both must match.
"""

from __future__ import annotations

import datetime as _datetime
from dataclasses import dataclass
from typing import Iterator

__all__ = [
    "CronExpression",
    "CronParseError",
    "iter_fire_times",
    "next_fire_times",
    "parse_cron",
]

_UTC = _datetime.timezone.utc
_ONE_DAY = _datetime.timedelta(days=1)
# The Gregorian calendar (including weekdays) repeats every 400 years, so a
# schedule that has not fired within that horizon never will.
_HORIZON_YEARS = 400

_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
         "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"],
        start=1,
    )
}
_WEEKDAY_NAMES = {
    name: index
    for index, name in enumerate(["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"])
}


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
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 7, _WEEKDAY_NAMES),
)


class CronParseError(ValueError):
    """Raised when a cron expression is malformed.

    ``field`` is the field name (``"minute"`` ... ``"day_of_week"``) or
    ``"expression"`` for whole-expression problems, ``token`` is the offending
    text and ``reason`` a short human-readable explanation.
    """

    def __init__(self, field: str, token: str, reason: str) -> None:
        super().__init__(f"{field}: {reason} (got {token!r})")
        self.field = field
        self.token = token
        self.reason = reason

    def to_dict(self) -> dict[str, str]:
        return {"field": self.field, "token": self.token, "reason": self.reason}


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; value sets are already expanded."""

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: _datetime.date) -> bool:
        if day.month not in self.months:
            return False
        dom_match = day.day in self.days_of_month
        # Python: Monday == 0; cron: Sunday == 0.
        dow_match = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: _datetime.datetime) -> bool:
        """Return whether ``moment`` (interpreted in UTC) is a fire time."""
        moment = _as_utc(moment)
        return (
            moment.second == 0
            and moment.microsecond == 0
            and moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )


def parse_cron(expression: str) -> CronExpression:
    """Parse a strict 5-field cron expression."""
    if not isinstance(expression, str):
        raise CronParseError("expression", repr(expression), "expression must be a string")
    fields = expression.split()
    if len(fields) != len(_FIELDS):
        raise CronParseError(
            "expression",
            expression,
            f"expected {len(_FIELDS)} whitespace-separated fields, found {len(fields)}",
        )
    values = [_parse_field(text, spec) for text, spec in zip(fields, _FIELDS)]
    days_of_week = frozenset(0 if day == 7 else day for day in values[4])
    return CronExpression(
        source=" ".join(fields),
        minutes=values[0],
        hours=values[1],
        days_of_month=values[2],
        months=values[3],
        days_of_week=days_of_week,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _parse_field(text: str, spec: _FieldSpec) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        values.update(_parse_item(item, spec))
    return frozenset(values)


def _parse_item(item: str, spec: _FieldSpec) -> range:
    if not item:
        raise CronParseError(spec.name, item, "empty list item")
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not step_text.isdigit() or not step_text.isascii():
            raise CronParseError(spec.name, item, "step must be a positive integer")
        step = int(step_text)
        if step == 0:
            raise CronParseError(spec.name, item, "step must not be zero")
    if base == "*":
        return range(spec.minimum, spec.maximum + 1, step)
    start_text, dash, end_text = base.partition("-")
    start = _parse_value(start_text, item, spec)
    if not dash:
        if slash:
            raise CronParseError(spec.name, item, "a step requires '*' or a range")
        return range(start, start + 1)
    end = _parse_value(end_text, item, spec)
    if start > end:
        raise CronParseError(spec.name, item, f"range start {start} is after end {end}")
    return range(start, end + 1, step)


def _parse_value(text: str, item: str, spec: _FieldSpec) -> int:
    if text.upper() in spec.names:
        return spec.names[text.upper()]
    if not text.isdigit() or not text.isascii():
        raise CronParseError(spec.name, item, f"invalid value {text!r}")
    value = int(text)
    if not spec.minimum <= value <= spec.maximum:
        raise CronParseError(
            spec.name,
            item,
            f"value {value} outside {spec.minimum}-{spec.maximum}",
        )
    return value


def _as_utc(moment: _datetime.datetime) -> _datetime.datetime:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return moment.astimezone(_UTC)


def _first_of_next_month(day: _datetime.date) -> _datetime.date:
    if day.month == 12:
        return _datetime.date(day.year + 1, 1, 1)
    return _datetime.date(day.year, day.month + 1, 1)


def _horizon(day: _datetime.date) -> _datetime.date:
    if day.year + _HORIZON_YEARS > _datetime.MAXYEAR:
        return _datetime.date.max
    return _datetime.date(day.year + _HORIZON_YEARS, 1, 1)


def iter_fire_times(
    expression: CronExpression | str,
    start: _datetime.datetime,
    *,
    inclusive: bool = False,
) -> Iterator[_datetime.datetime]:
    """Yield UTC fire times after ``start`` (or at it, if ``inclusive``).

    The iterator ends only if the expression can never fire again, e.g.
    ``0 0 30 2 *``.
    """
    cron = parse_cron(expression) if isinstance(expression, str) else expression
    start = _as_utc(start)
    candidate = start.replace(second=0, microsecond=0)
    if candidate < start or (candidate == start and not inclusive):
        candidate += _datetime.timedelta(minutes=1)

    hours = sorted(cron.hours)
    minutes = sorted(cron.minutes)
    day = candidate.date()
    horizon = _horizon(day)
    while day < horizon:
        if day.month not in cron.months:
            day = _first_of_next_month(day)
            continue
        if cron.matches_day(day):
            first_day = day == candidate.date()
            for hour in hours:
                if first_day and hour < candidate.hour:
                    continue
                for minute in minutes:
                    if first_day and (hour, minute) < (candidate.hour, candidate.minute):
                        continue
                    yield _datetime.datetime(
                        day.year, day.month, day.day, hour, minute, tzinfo=_UTC
                    )
            horizon = _horizon(day)
        if day == _datetime.date.max:
            return
        day += _ONE_DAY


def next_fire_times(
    expression: CronExpression | str,
    start: _datetime.datetime,
    count: int,
    *,
    inclusive: bool = False,
) -> list[_datetime.datetime]:
    """Return the next ``count`` UTC fire times after ``start``.

    Raises ``ValueError`` if ``count`` is negative or the expression never
    fires.
    """
    if count < 0:
        raise ValueError("count must be non-negative")
    result: list[_datetime.datetime] = []
    if count == 0:
        return result
    for moment in iter_fire_times(expression, start, inclusive=inclusive):
        result.append(moment)
        if len(result) == count:
            return result
    raise ValueError("cron expression never fires")
