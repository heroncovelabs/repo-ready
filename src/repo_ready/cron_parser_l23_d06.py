"""Strict 5-field cron expression parser and fire-time iterator (stdlib only).

An expression has exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a single
value or a ``low-high`` range, optionally followed by ``/step``; a single value
with a step (``5/15``) runs from that value to the field maximum.  Months
accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT`` (case-insensitive), also
inside ranges.  Anything else raises :class:`CronParseError`, which carries the
offending field, token and reason.

Day matching follows standard (Vixie) cron semantics: when both day-of-month
and day-of-week are restricted (their text does not start with ``*``) a day
matches if *either* field matches; otherwise both must match.  Fire times are
computed over UTC datetimes; naive datetimes are treated as UTC.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

# Every satisfiable expression fires at least once in a 400-year Gregorian
# cycle, so scanning further than that means the schedule never fires.
_MAX_SCAN_DAYS = 146_097


class CronParseError(ValueError):
    """Raised for malformed cron expressions.

    ``field`` names the cron field (``None`` for whole-expression errors),
    ``token`` is the offending text and ``reason`` explains the problem.
    """

    def __init__(self, reason: str, *, field: str | None = None, token: str = "") -> None:
        self.reason = reason
        self.field = field
        self.token = token
        where = f"{field} field" if field else "expression"
        detail = f" {token!r}" if token else ""
        super().__init__(f"invalid cron {where}{detail}: {reason}")


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: tuple[str, ...] = ()
    names_start: int = 0


_FIELDS = (
    _FieldSpec("minute", 0, 59),
    _FieldSpec("hour", 0, 23),
    _FieldSpec("day_of_month", 1, 31),
    _FieldSpec(
        "month",
        1,
        12,
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        1,
    ),
    _FieldSpec("day_of_week", 0, 7, ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"), 0),
)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; build one with :func:`parse_cron`."""

    source: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches(self, moment: datetime) -> bool:
        """Return whether the expression fires at ``moment``'s minute (UTC)."""
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self._day_matches(moment.date())
        )

    def iter_fire_times(self, start: datetime, *, inclusive: bool = False) -> Iterator[datetime]:
        """Yield fire times in ascending order after ``start`` (or at it if ``inclusive``)."""
        start = to_utc(start)
        floor = start.replace(second=0, microsecond=0)
        if floor < start or not inclusive:
            floor += timedelta(minutes=1)
        day = floor.date()
        days_without_fire = 0
        while days_without_fire <= _MAX_SCAN_DAYS:
            fired = False
            if self._day_matches(day):
                for hour in self.hours:
                    for minute in self.minutes:
                        candidate = datetime(
                            day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc
                        )
                        if candidate >= floor:
                            fired = True
                            yield candidate
            days_without_fire = 0 if fired else days_without_fire + 1
            day += timedelta(days=1)

    def next_fire_times(self, start: datetime, count: int) -> list[datetime]:
        """Return the next ``count`` fire times strictly after ``start``."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a non-negative integer")
        times: list[datetime] = []
        if count == 0:
            return times
        for moment in self.iter_fire_times(start):
            times.append(moment)
            if len(times) == count:
                break
        return times

    def _day_matches(self, day: date) -> bool:
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime; naive values are taken as UTC."""
    if not isinstance(moment, datetime):
        raise TypeError("expected a datetime")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def parse_cron(expression: str) -> CronExpression:
    """Parse a strict 5-field cron expression or raise :class:`CronParseError`."""
    if not isinstance(expression, str):
        raise CronParseError("expression must be a string")
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise CronParseError(
            f"expected {len(_FIELDS)} fields, got {len(parts)}", token=expression.strip()
        )
    minutes, hours, dom, months, dow = (
        _parse_field(text, spec) for text, spec in zip(parts, _FIELDS)
    )
    dow = frozenset(0 if value == 7 else value for value in dow)
    dom_restricted = not parts[2].startswith("*")
    dow_restricted = not parts[4].startswith("*")
    if dom_restricted and not dow_restricted and not any(
        day <= calendar.monthrange(2000, month)[1] for month in months for day in dom
    ):
        raise CronParseError(
            "day-of-month never occurs in the selected months",
            field="day_of_month",
            token=parts[2],
        )
    return CronExpression(
        source=" ".join(parts),
        minutes=tuple(sorted(minutes)),
        hours=tuple(sorted(hours)),
        days_of_month=frozenset(dom),
        months=frozenset(months),
        days_of_week=dow,
        dom_restricted=dom_restricted,
        dow_restricted=dow_restricted,
    )


def _parse_field(text: str, spec: _FieldSpec) -> set[int]:
    values: set[int] = set()
    for item in text.split(","):
        values.update(_parse_item(item, spec))
    return values


def _parse_item(item: str, spec: _FieldSpec) -> range:
    if not item:
        raise CronParseError("empty list item", field=spec.name, token=item)
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not (step_text.isascii() and step_text.isdigit()):
            raise CronParseError("step must be a positive integer", field=spec.name, token=item)
        step = int(step_text)
        if step == 0:
            raise CronParseError("step must not be zero", field=spec.name, token=item)

    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        low_text, _, high_text = base.partition("-")
        low = _parse_value(low_text, spec, item)
        high = _parse_value(high_text, spec, item)
        if low > high:
            raise CronParseError(
                f"range start {low} is greater than end {high}", field=spec.name, token=item
            )
    else:
        low = _parse_value(base, spec, item)
        high = spec.high if slash else low
    return range(low, high + 1, step)


def _parse_value(text: str, spec: _FieldSpec, item: str) -> int:
    upper = text.upper()
    if upper in spec.names:
        return spec.names.index(upper) + spec.names_start
    if not (text.isascii() and text.isdigit()):
        raise CronParseError(f"unrecognised value {text!r}", field=spec.name, token=item)
    value = int(text)
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            f"value {value} outside {spec.low}-{spec.high}", field=spec.name, token=item
        )
    return value
