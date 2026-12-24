"""Strict 5-field cron expression parser and UTC fire-time iterator.

An expression has exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a single
value ``a``, a range ``a-b``, or any of those followed by a step ``/n``
(``a/n`` means ``a-<field max>/n``).  Months accept ``jan``..``dec`` and
weekdays ``sun``..``sat`` (case-insensitive), including inside ranges.
Ranges never wrap around, steps must be positive, and macros such as
``@daily`` are not supported.  Every problem raises :class:`CronParseError`.

Day matching follows the standard (Vixie) cron rule: when both the
day-of-month and day-of-week fields are restricted (do not start with
``*``), a day matches if *either* field matches; otherwise both must match.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from itertools import islice

MONTH_NAMES = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
WEEKDAY_NAMES = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")

_MINUTE = timedelta(minutes=1)
# Longest possible length of each month (February counts its leap day).
_MAX_MONTH_DAYS = {1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}


class CronParseError(ValueError):
    """Raised for a malformed cron expression.

    ``field`` names the offending field (or ``"expression"`` for problems with
    the expression as a whole), ``value`` is the offending text and ``reason``
    explains what is wrong with it.
    """

    def __init__(self, field: str, value: str, reason: str) -> None:
        super().__init__(f"{field} field {value!r}: {reason}")
        self.field = field
        self.value = value
        self.reason = reason


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: Mapping[str, int] = field(default_factory=dict)


_MINUTE_SPEC = _FieldSpec("minute", 0, 59)
_HOUR_SPEC = _FieldSpec("hour", 0, 23)
_DOM_SPEC = _FieldSpec("day_of_month", 1, 31)
_MONTH_SPEC = _FieldSpec("month", 1, 12, {name: i for i, name in enumerate(MONTH_NAMES, start=1)})
_DOW_SPEC = _FieldSpec("day_of_week", 0, 7, {name: i for i, name in enumerate(WEEKDAY_NAMES)})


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

    def day_matches(self, day: date) -> bool:
        """Return whether ``day`` satisfies the day-of-month/day-of-week rule."""
        dom_ok = day.day in self.days_of_month
        dow_ok = day.isoweekday() % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Return whether the UTC minute containing ``moment`` fires."""
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and moment.month in self.months
            and self.day_matches(moment.date())
        )

    def iter_fire_times(self, after: datetime) -> Iterator[datetime]:
        """Yield fire times strictly after ``after``, in order, as UTC datetimes."""
        current = to_utc(after).replace(second=0, microsecond=0) + _MINUTE
        while True:
            if current.month not in self.months:
                current = _first_of_next_month(current)
            elif not self.day_matches(current.date()):
                current = (current + timedelta(days=1)).replace(hour=0, minute=0)
            elif current.hour not in self.hours:
                current = (current + timedelta(hours=1)).replace(minute=0)
            elif current.minute not in self.minutes:
                current += _MINUTE
            else:
                yield current
                current += _MINUTE

    def next_fire_times(self, after: datetime, count: int) -> list[datetime]:
        """Return the next ``count`` fire times strictly after ``after``."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        return list(islice(self.iter_fire_times(after), count))


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression, raising :class:`CronParseError` if invalid."""
    fields = expression.split()
    if len(fields) != 5:
        raise CronParseError("expression", expression, f"expected 5 fields, got {len(fields)}")
    minute, hour, dom, month, dow = fields
    minutes = _parse_field(_MINUTE_SPEC, minute)
    hours = _parse_field(_HOUR_SPEC, hour)
    days_of_month = _parse_field(_DOM_SPEC, dom)
    months = _parse_field(_MONTH_SPEC, month)
    days_of_week = frozenset(day % 7 for day in _parse_field(_DOW_SPEC, dow))
    dom_restricted = not dom.startswith("*")
    dow_restricted = not dow.startswith("*")
    # A day-of-month-only schedule such as "0 0 30 2 *" would never fire.
    if dom_restricted and not dow_restricted:
        if not any(day <= _MAX_MONTH_DAYS[m] for m in months for day in days_of_month):
            raise CronParseError("day_of_month", dom, f"no listed day exists in month field {month!r}")
    return CronExpression(
        source=expression,
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=days_of_week,
        dom_restricted=dom_restricted,
        dow_restricted=dow_restricted,
    )


def to_utc(moment: datetime) -> datetime:
    """Convert an aware datetime to UTC; naive datetimes are rejected."""
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"datetime must be timezone-aware, got naive {moment.isoformat()}")
    return moment.astimezone(timezone.utc)


def _parse_field(spec: _FieldSpec, text: str) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronParseError(spec.name, text, "empty list item")
        range_part, has_step, step_text = item.partition("/")
        step = _parse_number(spec, step_text, "step") if has_step else 1
        if step == 0:
            raise CronParseError(spec.name, item, "step must be positive")
        if range_part == "*":
            low, high = spec.low, spec.high
        elif "-" in range_part:
            start_text, _, end_text = range_part.partition("-")
            low = _parse_value(spec, start_text)
            high = _parse_value(spec, end_text)
            if low > high:
                raise CronParseError(spec.name, item, f"range start {low} exceeds range end {high}")
        else:
            low = _parse_value(spec, range_part)
            high = spec.high if has_step else low
        values.update(range(low, high + 1, step))
    return frozenset(values)


def _parse_value(spec: _FieldSpec, text: str) -> int:
    named = spec.names.get(text.lower())
    if named is not None:
        return named
    value = _parse_number(spec, text, "value")
    if not spec.low <= value <= spec.high:
        raise CronParseError(spec.name, text, f"value out of range {spec.low}-{spec.high}")
    return value


def _parse_number(spec: _FieldSpec, text: str, kind: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise CronParseError(spec.name, text, f"malformed {kind}")
    return int(text)


def _first_of_next_month(moment: datetime) -> datetime:
    if moment.month == 12:
        return moment.replace(year=moment.year + 1, month=1, day=1, hour=0, minute=0)
    return moment.replace(month=moment.month + 1, day=1, hour=0, minute=0)
