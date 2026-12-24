"""Strict 5-field cron expression parser and UTC fire-time iterator.

:func:`parse_cron` accepts exactly five whitespace-separated fields —
minute, hour, day-of-month, month and day-of-week — each built from ``*``,
single values, ``a-b`` ranges, ``/n`` steps and comma-separated lists.
Months accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT`` (case-insensitive);
day-of-week ``7`` is an alias for Sunday.  Anything else raises
:class:`CronParseError`, which records the offending field, its text and the
reason.

Day matching follows the standard (Vixie) cron rule: when both day-of-month
and day-of-week are restricted (neither starts with ``*``) a day fires if
*either* matches; otherwise both must match.  Fire times are computed over
UTC, so month lengths and leap years come straight from :mod:`datetime` and
the iteration is fully deterministic.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import islice

MONTH_NAMES = {
    name: number
    for number, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
WEEKDAY_NAMES = {
    name: number
    for number, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}
# Longest possible length of each month (February counts its leap day).
_MAX_MONTH_DAYS = {1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}


class CronParseError(ValueError):
    """Raised for a malformed cron expression.

    ``field`` names the offending field (or ``"expression"`` for errors that
    concern the whole string), ``value`` is the text that was rejected and
    ``reason`` explains why.
    """

    def __init__(self, field: str, value: str, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(f"{field} {value!r}: {reason}")


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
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
    """A parsed cron expression; build one with :func:`parse_cron`."""

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches(self, moment: datetime) -> bool:
        """Return whether the expression fires at ``moment`` (to the minute, UTC)."""
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and moment.month in self.months
            and self._day_matches(moment)
        )

    def iter_fire_times(self, after: datetime, *, inclusive: bool = False) -> Iterator[datetime]:
        """Yield fire times in ascending order, starting after ``after``.

        With ``inclusive=True`` a minute-aligned ``after`` is itself yielded
        when it matches.  Naive datetimes are taken to be UTC; yielded values
        are timezone-aware UTC datetimes.
        """
        after = to_utc(after)
        moment = after.replace(second=0, microsecond=0)
        if not (inclusive and moment == after):
            moment += timedelta(minutes=1)
        while True:
            if moment.month not in self.months:
                year, month = divmod(moment.year * 12 + moment.month, 12)
                moment = moment.replace(year=year, month=month + 1, day=1, hour=0, minute=0)
            elif not self._day_matches(moment):
                moment = moment.replace(hour=0, minute=0) + timedelta(days=1)
            elif moment.hour not in self.hours:
                moment = moment.replace(minute=0) + timedelta(hours=1)
            elif moment.minute not in self.minutes:
                moment += timedelta(minutes=1)
            else:
                yield moment
                moment += timedelta(minutes=1)

    def next_fire_times(self, after: datetime, count: int) -> list[datetime]:
        """Return the next ``count`` fire times strictly after ``after``."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        return list(islice(self.iter_fire_times(after), count))

    def _day_matches(self, moment: datetime) -> bool:
        dom_match = moment.day in self.days_of_month
        dow_match = (moment.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_match or dow_match
        return dom_match and dow_match


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime; naive values are taken as UTC."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def parse_cron(expression: str) -> CronExpression:
    """Parse a strict 5-field cron expression or raise :class:`CronParseError`."""
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise CronParseError(
            "expression", expression, f"expected {len(_FIELDS)} fields, got {len(parts)}"
        )
    minutes, hours, doms, months, dows = (
        _parse_field(text, spec) for text, spec in zip(parts, _FIELDS)
    )
    dows = frozenset(day % 7 for day in dows)
    dom_restricted = not parts[2].startswith("*")
    dow_restricted = not parts[4].startswith("*")
    if dom_restricted and not dow_restricted and not any(
        day <= _MAX_MONTH_DAYS[month] for day in doms for month in months
    ):
        raise CronParseError("day_of_month", parts[2], "never occurs in the selected months")
    return CronExpression(
        source=" ".join(parts),
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=dows,
        dom_restricted=dom_restricted,
        dow_restricted=dow_restricted,
    )


def _parse_field(text: str, spec: _FieldSpec) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronParseError(spec.name, text, "empty list element")
        base, has_step, step_text = item.partition("/")
        step = _parse_step(step_text, spec, item) if has_step else 1
        if base == "*":
            low, high = spec.low, spec.high
        elif "-" in base:
            start_text, _, end_text = base.partition("-")
            low = _parse_value(start_text, spec, item)
            high = _parse_value(end_text, spec, item)
            if low > high:
                raise CronParseError(spec.name, item, f"range start {low} exceeds end {high}")
        else:
            low = _parse_value(base, spec, item)
            high = spec.high if has_step else low
        values.update(range(low, high + 1, step))
    return frozenset(values)


def _parse_step(text: str, spec: _FieldSpec, item: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise CronParseError(spec.name, item, f"step {text!r} is not a positive integer")
    step = int(text)
    if step == 0:
        raise CronParseError(spec.name, item, "step must be greater than zero")
    return step


def _parse_value(text: str, spec: _FieldSpec, item: str) -> int:
    if text.isascii() and text.isdigit():
        value = int(text)
    elif text.upper() in spec.names:
        value = spec.names[text.upper()]
    else:
        raise CronParseError(spec.name, item, f"invalid value {text!r}")
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            spec.name, item, f"value {value} outside {spec.low}-{spec.high}"
        )
    return value
