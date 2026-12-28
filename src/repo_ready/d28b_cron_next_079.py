"""Next-fire timestamps for standard 5-field cron expressions (variant d28b-079).

``parse_cron`` turns an expression such as ``"*/15 9-17 * * MON-FRI"`` into a
:class:`CronSchedule`; ``next_fire`` returns the first matching minute strictly
after a timezone-aware instant, and ``next_fires`` returns several in
ascending order.  All results are UTC.

Supported field syntax: ``*``, single values, ranges ``a-b``, steps ``*/n``,
``a-b/n`` and ``a/n`` (from ``a`` to the field maximum), and comma-separated
lists of those.  Months accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT``
(case-insensitive); weekday ``7`` is an alias for Sunday (``0``).  As in
Vixie cron, when both day-of-month and day-of-week are restricted (do not
start with ``*``) a day matches if *either* field matches.

Malformed expressions raise ``ValueError``; wrong argument types raise
``TypeError``.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "MAX_SEARCH_YEARS",
    "CronSchedule",
    "next_fire",
    "next_fires",
    "parse_cron",
]

# The Gregorian calendar repeats every 400 years, so a schedule with no match
# in that window never fires.
MAX_SEARCH_YEARS = 400

_NUMBER_RE = re.compile(r"[0-9]+")
_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_WEEKDAY_NAMES = {
    name: index for index, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    star_high: int
    names: dict[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, 59, {}),
    _FieldSpec("hour", 0, 23, 23, {}),
    _FieldSpec("day-of-month", 1, 31, 31, {}),
    _FieldSpec("month", 1, 12, 12, _MONTH_NAMES),
    _FieldSpec("day-of-week", 0, 7, 6, _WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; each field is a sorted tuple of allowed values.

    ``days_of_week`` uses ``0`` for Sunday through ``6`` for Saturday.
    """

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    day_of_month_restricted: bool
    day_of_week_restricted: bool

    def matches_day(self, moment: datetime) -> bool:
        """Return whether the calendar day of ``moment`` satisfies the day fields."""
        dom_ok = moment.day in self.days_of_month
        dow_ok = (moment.isoweekday() % 7) in self.days_of_week
        if self.day_of_month_restricted and self.day_of_week_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


def _parse_value(text: str, spec: _FieldSpec) -> int:
    if _NUMBER_RE.fullmatch(text):
        value = int(text)
    elif text.upper() in spec.names:
        value = spec.names[text.upper()]
    else:
        raise ValueError(f"invalid {spec.name} value {text!r}")
    if not spec.low <= value <= spec.high:
        raise ValueError(f"{spec.name} value {value} outside {spec.low}-{spec.high}")
    return value


def _parse_item(item: str, spec: _FieldSpec) -> set[int]:
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not _NUMBER_RE.fullmatch(step_text) or int(step_text) == 0:
            raise ValueError(f"invalid {spec.name} step {step_text!r}")
        step = int(step_text)
    if base == "*":
        start, end = spec.low, spec.star_high
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        start, end = _parse_value(start_text, spec), _parse_value(end_text, spec)
        if start > end:
            raise ValueError(f"{spec.name} range {base!r} is reversed")
    else:
        start = _parse_value(base, spec)
        end = spec.high if slash else start
    return set(range(start, end + 1, step))


def _parse_field(text: str, spec: _FieldSpec) -> tuple[int, ...]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise ValueError(f"empty item in {spec.name} field {text!r}")
        values |= _parse_item(item, spec)
    if spec.name == "day-of-week" and 7 in values:
        values = (values - {7}) | {0}
    return tuple(sorted(values))


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression (minute hour day-of-month month day-of-week)."""
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise ValueError(f"expected 5 cron fields, got {len(parts)}")
    minutes, hours, days, months, weekdays = (
        _parse_field(part, spec) for part, spec in zip(parts, _FIELDS)
    )
    return CronSchedule(
        minutes=minutes,
        hours=hours,
        days_of_month=days,
        months=months,
        days_of_week=weekdays,
        day_of_month_restricted=not parts[2].startswith("*"),
        day_of_week_restricted=not parts[4].startswith("*"),
    )


def _as_schedule(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def _next_month_start(moment: datetime) -> datetime:
    if moment.month == 12:
        return moment.replace(year=moment.year + 1, month=1, day=1, hour=0, minute=0)
    return moment.replace(month=moment.month + 1, day=1, hour=0, minute=0)


def next_fire(schedule: CronSchedule | str, after: datetime) -> datetime:
    """Return the first UTC minute strictly after ``after`` matching ``schedule``.

    ``after`` must be timezone-aware.  Raises ``ValueError`` when the schedule
    never fires (for example ``"0 0 30 2 *"``) or the result would fall
    beyond the range of :class:`datetime`.
    """
    parsed = _as_schedule(schedule)
    if not isinstance(after, datetime):
        raise TypeError("after must be a datetime")
    if after.tzinfo is None or after.utcoffset() is None:
        raise ValueError("after must be timezone-aware")
    start = after.astimezone(timezone.utc).replace(second=0, microsecond=0)
    limit_year = start.year + MAX_SEARCH_YEARS
    try:
        moment = start + timedelta(minutes=1)
        while moment.year <= limit_year:
            if moment.month not in parsed.months:
                moment = _next_month_start(moment)
            elif not parsed.matches_day(moment):
                moment = moment.replace(hour=0, minute=0) + timedelta(days=1)
            elif moment.hour not in parsed.hours:
                moment = moment.replace(minute=0) + timedelta(hours=1)
            elif moment.minute not in parsed.minutes:
                moment += timedelta(minutes=1)
            else:
                return moment
    except (OverflowError, ValueError):
        # ``datetime`` arithmetic raises OverflowError, ``replace`` ValueError, past year 9999.
        raise ValueError("next fire time is beyond the supported datetime range") from None
    raise ValueError("cron expression never fires")


def next_fires(schedule: CronSchedule | str, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` fire times after ``after`` in ascending order."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an int")
    if count < 0:
        raise ValueError("count must be non-negative")
    parsed = _as_schedule(schedule)
    fires: list[datetime] = []
    moment = after
    for _ in range(count):
        moment = next_fire(parsed, moment)
        fires.append(moment)
    return fires
