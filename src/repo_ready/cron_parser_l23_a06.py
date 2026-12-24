"""Strict 5-field cron expression parser and UTC fire-time iterator.

:func:`parse_cron` accepts the classic ``minute hour day-of-month month
day-of-week`` form.  Each field is a comma-separated list of items, where an
item is ``*``, a single value, or a ``low-high`` range, and ``*`` or a range
may carry a ``/step`` suffix.  Months accept ``jan``..``dec`` and weekdays
``sun``..``sat`` (case-insensitive); weekday ``7`` is an alias for Sunday.
Anything else raises :class:`CronParseError`, which names the offending
field, token and reason.

Day matching follows Vixie cron: when both day-of-month and day-of-week are
restricted, a day matches if *either* matches; when one of them starts with
``*`` it is unrestricted and only the other one decides.

Fire times are computed over timezone-aware datetimes normalised to UTC, so
there is no daylight-saving ambiguity and results are fully deterministic.
"""

from __future__ import annotations

from calendar import monthrange
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_MONTH_NAMES = {
    name: number
    for number, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}
_WEEKDAY_NAMES = {
    name: number for number, name in enumerate(("sun", "mon", "tue", "wed", "thu", "fri", "sat"))
}
# Longest possible length of each month (2000 is a leap year, so February has 29).
_MAX_MONTH_DAYS = {month: monthrange(2000, month)[1] for month in range(1, 13)}
# Any expression that can fire at all fires within this many years: the
# longest gap is Feb 29 across a skipped century leap year (e.g. 2096 -> 2104).
_SEARCH_YEARS = 9


class CronParseError(ValueError):
    """Raised for a malformed cron expression.

    ``field`` is the cron field name (or ``"expression"`` for whole-expression
    problems), ``token`` the offending text and ``reason`` a short explanation.
    """

    def __init__(self, field: str, token: str, reason: str) -> None:
        self.field = field
        self.token = token
        self.reason = reason
        super().__init__(f"{field}: {reason} ({token!r})")


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: Mapping[str, int]


_MINUTE = _FieldSpec("minute", 0, 59, {})
_HOUR = _FieldSpec("hour", 0, 23, {})
_DAY_OF_MONTH = _FieldSpec("day_of_month", 1, 31, {})
_MONTH = _FieldSpec("month", 1, 12, _MONTH_NAMES)
_DAY_OF_WEEK = _FieldSpec("day_of_week", 0, 7, _WEEKDAY_NAMES)
_FIELDS = (_MINUTE, _HOUR, _DAY_OF_MONTH, _MONTH, _DAY_OF_WEEK)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; weekdays use 0 = Sunday .. 6 = Saturday."""

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches(self, moment: datetime) -> bool:
        """Return whether the expression fires at ``moment``'s UTC minute."""
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and moment.month in self.months
            and self._day_matches(moment.year, moment.month, moment.day)
        )

    def next_fire(self, after: datetime) -> datetime:
        """Return the first fire time strictly after ``after``, in UTC."""
        start = to_utc(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
        for year in range(start.year, start.year + _SEARCH_YEARS + 1):
            for month in sorted(self.months):
                if (year, month) < (start.year, start.month):
                    continue
                first_day = start.day if (year, month) == (start.year, start.month) else 1
                for day in range(first_day, monthrange(year, month)[1] + 1):
                    if not self._day_matches(year, month, day):
                        continue
                    is_start_day = (year, month, day) == (start.year, start.month, start.day)
                    floor = (start.hour, start.minute) if is_start_day else (0, 0)
                    for hour in sorted(self.hours):
                        for minute in sorted(self.minutes):
                            if (hour, minute) >= floor:
                                return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
        # Unreachable: parse_cron rejects expressions that can never fire.
        raise RuntimeError(f"no fire time for {self.source!r} within {_SEARCH_YEARS} years")

    def iter_fire_times(self, after: datetime) -> Iterator[datetime]:
        """Yield fire times strictly after ``after`` in ascending order, forever."""
        moment = after
        while True:
            moment = self.next_fire(moment)
            yield moment

    def next_fire_times(self, after: datetime, count: int) -> list[datetime]:
        """Return the next ``count`` fire times strictly after ``after``."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        fire_times = self.iter_fire_times(after)
        return [next(fire_times) for _ in range(count)]

    def _day_matches(self, year: int, month: int, day: int) -> bool:
        dom_match = day in self.days_of_month
        dow_match = (datetime(year, month, day).weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_match or dow_match
        return dom_match and dow_match


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression, raising :class:`CronParseError`."""
    fields = expression.split()
    if len(fields) != len(_FIELDS):
        raise CronParseError(
            "expression", expression, f"expected {len(_FIELDS)} fields, got {len(fields)}"
        )
    minutes, hours, days_of_month, months, days_of_week = (
        _parse_field(spec, text) for spec, text in zip(_FIELDS, fields)
    )
    days_of_week = frozenset(0 if day == 7 else day for day in days_of_week)
    cron = CronExpression(
        source=expression,
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=days_of_week,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )
    longest_month = max(_MAX_MONTH_DAYS[month] for month in months)
    if cron.dom_restricted and not cron.dow_restricted and min(days_of_month) > longest_month:
        raise CronParseError("day_of_month", fields[2], "day never occurs in the selected months")
    return cron


def _parse_field(spec: _FieldSpec, text: str) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronParseError(spec.name, text, "empty list item")
        base, has_step, step_text = item.partition("/")
        step = _parse_step(spec, step_text) if has_step else 1
        if base == "*":
            low, high = spec.low, spec.high
        elif "-" in base:
            low_text, _, high_text = base.partition("-")
            low, high = _parse_value(spec, low_text), _parse_value(spec, high_text)
            if low > high:
                raise CronParseError(spec.name, item, "range start exceeds range end")
        elif has_step:
            raise CronParseError(spec.name, item, "step requires '*' or a range")
        else:
            low = high = _parse_value(spec, base)
        values.update(range(low, high + 1, step))
    return frozenset(values)


def _parse_step(spec: _FieldSpec, text: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise CronParseError(spec.name, text, "step must be a positive integer")
    step = int(text)
    if step == 0:
        raise CronParseError(spec.name, text, "step must not be zero")
    return step


def _parse_value(spec: _FieldSpec, text: str) -> int:
    if text.isascii() and text.isdigit():
        value = int(text)
        if not spec.low <= value <= spec.high:
            raise CronParseError(
                spec.name, text, f"value out of range {spec.low}-{spec.high}"
            )
        return value
    if text.lower() in spec.names:
        return spec.names[text.lower()]
    raise CronParseError(spec.name, text, "malformed value")


def to_utc(moment: datetime) -> datetime:
    """Convert a timezone-aware datetime to UTC; naive datetimes are rejected."""
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return moment.astimezone(timezone.utc)
