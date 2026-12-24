"""Strict 5-field cron expression parser and UTC fire-time iterator.

An expression has exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items, where an item is one of:

- ``*`` (every value), optionally stepped: ``*/15``;
- a single value: ``5``, ``JAN``, ``mon``;
- an inclusive range ``a-b`` with ``a <= b``, optionally stepped: ``1-10/3``;
- a stepped start ``a/n``, meaning ``a-<field max>/n``.

Month names (``JAN``..``DEC``) and weekday names (``SUN``..``SAT``) are
case-insensitive and may appear anywhere a number may.  Wrap-around ranges
(``FRI-MON``), zero steps, out-of-range values and malformed items are
rejected with a :class:`CronParseError` naming the field and the reason.

Day matching follows the standard (Vixie) cron rule: when both the
day-of-month and day-of-week fields are restricted (neither starts with
``*``) a day matches if *either* field matches; otherwise both must match,
which in practice means only the restricted one matters.

Fire times are computed on UTC minutes.  Naive datetimes are treated as UTC;
aware datetimes are converted to UTC.  Results are always aware UTC
datetimes, so iteration is deterministic regardless of the host timezone.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

FIELD_NAMES = ("minute", "hour", "day_of_month", "month", "day_of_week")

_BOUNDS = {
    "minute": (0, 59),
    "hour": (0, 23),
    "day_of_month": (1, 31),
    "month": (1, 12),
    "day_of_week": (0, 7),
}

_MONTH_NAMES = {
    name.upper(): number for number, name in enumerate(calendar.month_abbr) if name
}
_WEEKDAY_NAMES = {
    "SUN": 0, "MON": 1, "TUE": 2, "WED": 3, "THU": 4, "FRI": 5, "SAT": 6,
}
_NAMES = {"month": _MONTH_NAMES, "day_of_week": _WEEKDAY_NAMES}

# Longest possible month length per month, used to reject impossible dates.
_MAX_MONTH_DAYS = {month: calendar.monthrange(2000, month)[1] for month in range(1, 13)}

# Upper bound for searching the next fire time.  Any satisfiable expression
# fires within one 400-year Gregorian cycle.
_SEARCH_HORIZON_YEARS = 400


class CronParseError(ValueError):
    """A cron expression could not be parsed.

    ``field`` is one of :data:`FIELD_NAMES`, or ``"expression"`` for errors
    about the expression as a whole; ``token`` is the offending text and
    ``reason`` a short human-readable explanation.
    """

    def __init__(self, field: str, token: str, reason: str) -> None:
        super().__init__(f"{field}: {reason} ({token!r})")
        self.field = field
        self.token = token
        self.reason = reason


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; value sets use ``0`` for Sunday."""

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches(self, moment: datetime) -> bool:
        """Return True if the expression fires at ``moment``'s UTC minute."""
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and moment.month in self.months
            and self._day_matches(moment)
        )

    def _day_matches(self, moment: datetime) -> bool:
        dom_ok = moment.day in self.days_of_month
        # datetime.weekday() is Monday=0; cron is Sunday=0.
        dow_ok = (moment.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression or raise :class:`CronParseError`."""
    if not isinstance(expression, str):
        raise CronParseError("expression", repr(type(expression)), "expression must be a string")
    fields = expression.split()
    if len(fields) != len(FIELD_NAMES):
        raise CronParseError(
            "expression", expression, f"expected 5 fields, got {len(fields)}"
        )
    values = {name: _parse_field(name, text) for name, text in zip(FIELD_NAMES, fields)}
    dow = frozenset(0 if day == 7 else day for day in values["day_of_week"])
    cron = CronExpression(
        source=" ".join(fields),
        minutes=values["minute"],
        hours=values["hour"],
        days_of_month=values["day_of_month"],
        months=values["month"],
        days_of_week=dow,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )
    _check_satisfiable(cron, fields[2])
    return cron


def iter_fire_times(
    expression: CronExpression | str, start: datetime, *, inclusive: bool = False
) -> Iterator[datetime]:
    """Yield fire times in ascending order, starting after ``start``.

    With ``inclusive=True`` a fire time equal to ``start`` (truncated to the
    minute) is also yielded.
    """
    cron = parse_cron(expression) if isinstance(expression, str) else expression
    candidate = to_utc(start).replace(second=0, microsecond=0)
    if not inclusive or candidate != to_utc(start):
        candidate += timedelta(minutes=1)
    while True:
        candidate = _next_match(cron, candidate)
        yield candidate
        candidate += timedelta(minutes=1)


def next_fire_times(
    expression: CronExpression | str, start: datetime, count: int, *, inclusive: bool = False
) -> list[datetime]:
    """Return the next ``count`` fire times after ``start`` (see :func:`iter_fire_times`)."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    times = iter_fire_times(expression, start, inclusive=inclusive)
    return [next(times) for _ in range(count)]


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime (naive values are taken as UTC)."""
    if not isinstance(moment, datetime):
        raise TypeError("expected a datetime")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _parse_field(name: str, text: str) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronParseError(name, text, "empty list item")
        values.update(_parse_item(name, item))
    return frozenset(values)


def _parse_item(name: str, item: str) -> range:
    low, high = _BOUNDS[name]
    base, sep, step_text = item.partition("/")
    step = 1
    if sep:
        if not step_text.isdecimal():
            raise CronParseError(name, item, "step must be a positive integer")
        step = int(step_text)
        if step == 0:
            raise CronParseError(name, item, "step must not be zero")
    if base == "*":
        return range(low, high + 1, step)
    start_text, dash, end_text = base.partition("-")
    start = _parse_value(name, start_text, item)
    if dash:
        end = _parse_value(name, end_text, item)
        if start > end:
            raise CronParseError(name, item, f"range start {start} is after end {end}")
    else:
        end = high if sep else start
    return range(start, end + 1, step)


def _parse_value(name: str, text: str, item: str) -> int:
    names = _NAMES.get(name, {})
    if text.upper() in names:
        return names[text.upper()]
    if not text.isdecimal():
        raise CronParseError(name, item, f"invalid value {text!r}")
    value = int(text)
    low, high = _BOUNDS[name]
    if not low <= value <= high:
        raise CronParseError(name, item, f"value {value} outside {low}-{high}")
    return value


def _check_satisfiable(cron: CronExpression, dom_text: str) -> None:
    """Reject day-of-month values that never occur in any selected month."""
    if cron.dow_restricted and cron.dom_restricted:
        return  # the weekday half of the union can always fire
    longest = max(_MAX_MONTH_DAYS[month] for month in cron.months)
    if min(cron.days_of_month) > longest:
        raise CronParseError(
            "day_of_month", dom_text, "day never occurs in the selected months"
        )


def _next_match(cron: CronExpression, candidate: datetime) -> datetime:
    """Return the first matching minute at or after ``candidate``."""
    limit_year = candidate.year + _SEARCH_HORIZON_YEARS
    while candidate.year <= limit_year:
        if candidate.month not in cron.months:
            candidate = _start_of_next_month(candidate)
        elif not cron._day_matches(candidate):
            candidate = candidate.replace(hour=0, minute=0) + timedelta(days=1)
        elif candidate.hour not in cron.hours:
            candidate = candidate.replace(minute=0) + timedelta(hours=1)
        elif candidate.minute not in cron.minutes:
            later = [m for m in cron.minutes if m > candidate.minute]
            if later:
                candidate = candidate.replace(minute=min(later))
            else:
                candidate = candidate.replace(minute=0) + timedelta(hours=1)
        else:
            return candidate
    raise ValueError(f"no fire time for {cron.source!r} within {_SEARCH_HORIZON_YEARS} years")


def _start_of_next_month(moment: datetime) -> datetime:
    if moment.month == 12:
        return moment.replace(year=moment.year + 1, month=1, day=1, hour=0, minute=0)
    return moment.replace(month=moment.month + 1, day=1, hour=0, minute=0)
