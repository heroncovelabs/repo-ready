"""Strict 5-field cron expression parser and UTC fire-time iterator.

An expression has exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a single
value or an inclusive range ``a-b``, optionally followed by a step ``/n``
(``*/15``, ``1-30/5``).  A step needs a ``*`` or range base, so ``5/10`` is
rejected.  Months accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT``, case
insensitively, anywhere a number is allowed.  Anything else raises
:class:`CronParseError`, which records the field, the offending token and the
reason.

Day matching follows Vixie cron: when both the day-of-month and day-of-week
fields are restricted (do not start with ``*``) a day matches if *either*
field matches; otherwise both must match.  Fire times are computed in UTC.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import islice

FIELD_NAMES = ("minute", "hour", "day_of_month", "month", "day_of_week")

_MONTH_NAMES = {
    name.upper(): number for number, name in enumerate(calendar.month_abbr) if name
}
_WEEKDAY_NAMES = {
    "SUN": 0, "MON": 1, "TUE": 2, "WED": 3, "THU": 4, "FRI": 5, "SAT": 6,
}
# Longest length of each month in any year (February counts its leap day).
_MAX_MONTH_DAYS = {month: calendar.monthrange(2000, month)[1] for month in range(1, 13)}


class CronParseError(ValueError):
    """Raised for malformed cron expressions.

    ``field`` is one of :data:`FIELD_NAMES` (``None`` when the expression as a
    whole is malformed), ``token`` is the offending text and ``reason`` a short
    human-readable explanation.
    """

    def __init__(self, reason: str, *, field: str | None = None, token: str = "") -> None:
        self.reason = reason
        self.field = field
        self.token = token
        where = f"{field}: " if field else ""
        super().__init__(f"{where}{reason} (in {token!r})")


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_SPECS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day_of_month", 1, 31, {}),
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 7, _WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; each field is a sorted tuple of values."""

    source: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return whether ``day`` satisfies the month, dom and dow fields."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Return whether the UTC minute containing ``moment`` is a fire time."""
        moment = ensure_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )


def ensure_utc(moment: datetime) -> datetime:
    """Return ``moment`` in UTC; naive datetimes are taken to be UTC already."""
    if not isinstance(moment, datetime):
        raise TypeError(f"expected a datetime, got {type(moment).__name__}")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression or raise :class:`CronParseError`."""
    if not isinstance(expression, str):
        raise CronParseError("expression must be a string", token=repr(expression))
    fields = expression.split()
    if len(fields) != len(_SPECS):
        raise CronParseError(
            f"expected {len(_SPECS)} fields, got {len(fields)}", token=expression
        )
    values = [_parse_field(text, spec) for text, spec in zip(fields, _SPECS)]
    minutes, hours, days_of_month, months, days_of_week = values
    days_of_week = tuple(sorted({day % 7 for day in days_of_week}))
    dom_restricted = not fields[2].startswith("*")
    dow_restricted = not fields[4].startswith("*")
    if not (dow_restricted and dom_restricted) and not any(
        day <= _MAX_MONTH_DAYS[month] for month in months for day in days_of_month
    ):
        raise CronParseError(
            "day never occurs in any selected month", field="day_of_month", token=fields[2]
        )
    return CronExpression(
        source=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=days_of_week,
        dom_restricted=dom_restricted,
        dow_restricted=dow_restricted,
    )


def _parse_field(text: str, spec: _FieldSpec) -> tuple[int, ...]:
    selected: set[int] = set()
    for item in text.split(","):
        selected.update(_parse_item(item, spec))
    return tuple(sorted(selected))


def _parse_item(item: str, spec: _FieldSpec) -> range:
    if not item:
        raise CronParseError("empty list item", field=spec.name, token=item)
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        step = _parse_number(step_text, spec, item, "step")
        if step == 0:
            raise CronParseError("step must be positive", field=spec.name, token=item)
    if base == "*":
        return range(spec.low, spec.high + 1, step)
    start_text, dash, end_text = base.partition("-")
    start = _parse_value(start_text, spec, item)
    if not dash:
        if slash:
            raise CronParseError(
                "step requires '*' or a range", field=spec.name, token=item
            )
        return range(start, start + 1)
    end = _parse_value(end_text, spec, item)
    if start > end:
        raise CronParseError(
            f"range start {start} is after end {end}", field=spec.name, token=item
        )
    return range(start, end + 1, step)


def _parse_value(text: str, spec: _FieldSpec, item: str) -> int:
    named = spec.names.get(text.upper())
    if named is not None:
        return named
    value = _parse_number(text, spec, item, "value")
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            f"value {value} outside {spec.low}-{spec.high}", field=spec.name, token=item
        )
    return value


def _parse_number(text: str, spec: _FieldSpec, item: str, what: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise CronParseError(f"invalid {what} {text!r}", field=spec.name, token=item)
    return int(text)


def iter_fire_times(expression: CronExpression, after: datetime) -> Iterator[datetime]:
    """Yield UTC fire times strictly after ``after``, in ascending order.

    Months not selected by the expression are skipped whole, so sparse
    schedules such as ``0 0 29 2 *`` stay cheap.  Iteration stops at the end
    of year 9999, the limit of :class:`datetime`.
    """
    start = ensure_utc(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
    times_of_day = [(hour, minute) for hour in expression.hours for minute in expression.minutes]
    year, month, first_day = start.year, start.month, start.day
    while year <= datetime.max.year:
        if month in expression.months:
            for day in range(first_day, calendar.monthrange(year, month)[1] + 1):
                if not expression.matches_day(date(year, month, day)):
                    continue
                for hour, minute in times_of_day:
                    candidate = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
                    if candidate >= start:
                        yield candidate
        first_day = 1
        month += 1
        if month > 12:
            year, month = year + 1, 1


def next_fire_times(
    expression: CronExpression | str, after: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` UTC fire times strictly after ``after``."""
    if count < 0:
        raise ValueError("count must be non-negative")
    if isinstance(expression, str):
        expression = parse_cron(expression)
    return list(islice(iter_fire_times(expression, after), count))
