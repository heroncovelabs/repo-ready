"""Next-fire times for standard 5-field cron expressions (variant d28b-009).

``parse_cron`` turns ``"minute hour day-of-month month day-of-week"`` into an
immutable :class:`CronSchedule`; ``next_fire`` and ``next_fires`` return the
UTC instants at which that schedule fires strictly after a given moment.

Each field accepts ``*``, single values, ranges ``a-b``, steps ``*/n``,
``a-b/n`` and ``a/n`` (``a`` up to the field maximum), and comma-separated
lists of those.  Months accept ``JAN``-``DEC`` and days of week ``SUN``-``SAT``
(case-insensitive); day of week ``7`` is Sunday, like ``0``.  Following Vixie
cron, when both day fields are restricted (neither starts with ``*``) a day
matches if *either* field matches; otherwise both must match.

Validation is strict: anything else (macros such as ``@daily``, ``?``, ``L``,
``W``, ``#``, signs, out-of-range values, reversed ranges, zero steps, empty
list items, a wrong field count, or day/month combinations that can never
occur such as ``30 2``) raises ``ValueError``; wrong argument types raise
``TypeError``.  Only the standard library is used and results are fully
deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta

__all__ = [
    "MAX_SEARCH_YEARS",
    "CronSchedule",
    "next_fire",
    "next_fires",
    "parse_cron",
]

# Feb 29 restricted by day of month alone can be up to 8 years apart
# (e.g. 2096 -> 2104), so a 10-year window always finds a valid schedule.
MAX_SEARCH_YEARS = 10

_NUMBER_RE = re.compile(r"[0-9]+")
_MONTH_NAMES = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_DOW_NAMES = ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT")
# Longest possible length of each month, counting Feb 29 in leap years.
_MAX_MONTH_DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_MINUTE = _FieldSpec("minute", 0, 59, {})
_HOUR = _FieldSpec("hour", 0, 23, {})
_DAY_OF_MONTH = _FieldSpec("day-of-month", 1, 31, {})
_MONTH = _FieldSpec("month", 1, 12, {name: i for i, name in enumerate(_MONTH_NAMES, start=1)})
# 7 is accepted as an alias for Sunday and folded to 0 after parsing.
_DAY_OF_WEEK = _FieldSpec("day-of-week", 0, 7, {name: i for i, name in enumerate(_DOW_NAMES)})


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; every value tuple is sorted and duplicate-free.

    ``days_of_week`` uses cron numbering (0 = Sunday ... 6 = Saturday).
    ``day_of_month_any`` / ``day_of_week_any`` record whether the field
    started with ``*``, which selects AND (either flag set) or OR (neither
    set) matching of the two day fields.
    """

    expression: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    day_of_month_any: bool
    day_of_week_any: bool

    def matches(self, moment: datetime) -> bool:
        """Return whether the schedule fires during the UTC minute of ``moment``."""
        moment = _to_utc(moment, "moment")
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and moment.month in self.months
            and self._matches_day(moment)
        )

    def _matches_day(self, moment: datetime) -> bool:
        dom_ok = moment.day in self.days_of_month
        dow_ok = (moment.weekday() + 1) % 7 in self.days_of_week
        if self.day_of_month_any or self.day_of_week_any:
            return dom_ok and dow_ok
        return dom_ok or dow_ok


def _parse_value(token: str, spec: _FieldSpec, raw: str) -> int:
    if _NUMBER_RE.fullmatch(token):
        value = int(token)
    elif token.upper() in spec.names:
        value = spec.names[token.upper()]
    else:
        raise ValueError(f"invalid {spec.name} value {token!r} in {raw!r}")
    if not spec.low <= value <= spec.high:
        raise ValueError(
            f"{spec.name} value {value} out of range {spec.low}-{spec.high} in {raw!r}"
        )
    return value


def _parse_item(item: str, spec: _FieldSpec, raw: str) -> range:
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not _NUMBER_RE.fullmatch(step_text) or int(step_text) == 0:
            raise ValueError(f"invalid {spec.name} step {step_text!r} in {raw!r}")
        step = int(step_text)
    if base == "*":
        return range(spec.low, spec.high + 1, step)
    start_text, dash, end_text = base.partition("-")
    start = _parse_value(start_text, spec, raw)
    if dash:
        end = _parse_value(end_text, spec, raw)
        if end < start:
            raise ValueError(f"reversed {spec.name} range {base!r} in {raw!r}")
    else:
        end = spec.high if slash else start
    return range(start, end + 1, step)


def _parse_field(raw: str, spec: _FieldSpec) -> tuple[int, ...]:
    values: set[int] = set()
    for item in raw.split(","):
        if not item:
            raise ValueError(f"empty item in {spec.name} field {raw!r}")
        values.update(_parse_item(item, spec, raw))
    return tuple(sorted(values))


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression into a :class:`CronSchedule`."""
    if not isinstance(expression, str):
        raise TypeError(f"expression must be a str, not {type(expression).__name__}")
    fields = expression.split()
    if not fields:
        raise ValueError("cron expression is empty")
    if len(fields) != 5:
        raise ValueError(f"cron expression must have 5 fields, got {len(fields)}: {expression!r}")
    minute, hour, dom, month, dow = fields
    days_of_week = tuple(sorted({value % 7 for value in _parse_field(dow, _DAY_OF_WEEK)}))
    schedule = CronSchedule(
        expression=" ".join(fields),
        minutes=_parse_field(minute, _MINUTE),
        hours=_parse_field(hour, _HOUR),
        days_of_month=_parse_field(dom, _DAY_OF_MONTH),
        months=_parse_field(month, _MONTH),
        days_of_week=days_of_week,
        day_of_month_any=dom.startswith("*"),
        day_of_week_any=dow.startswith("*"),
    )
    # With AND matching, the day of month alone must fit some selected month.
    if schedule.day_of_week_any and not any(
        day <= _MAX_MONTH_DAYS[month - 1]
        for month in schedule.months
        for day in schedule.days_of_month
    ):
        raise ValueError(f"cron expression can never fire: {expression!r}")
    return schedule


def _to_utc(moment: datetime, name: str) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(moment).__name__}")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return moment.astimezone(UTC)


def _coerce_schedule(schedule: str | CronSchedule) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def _next_time_in_day(schedule: CronSchedule, hour: int, minute: int) -> tuple[int, int] | None:
    """Return the first ``(hour, minute)`` at or after the given one, if any."""
    for candidate_hour in schedule.hours:
        if candidate_hour > hour:
            return candidate_hour, schedule.minutes[0]
        if candidate_hour == hour:
            for candidate_minute in schedule.minutes:
                if candidate_minute >= minute:
                    return candidate_hour, candidate_minute
    return None


def _search(schedule: CronSchedule, start: datetime) -> datetime:
    """Return the first firing at or after ``start`` (UTC, whole minute)."""
    limit_year = start.year + MAX_SEARCH_YEARS
    candidate = start
    try:
        while candidate.year <= limit_year:
            if candidate.month not in schedule.months:
                year, month = divmod(candidate.year * 12 + candidate.month, 12)
                candidate = datetime(year, month + 1, 1, tzinfo=UTC)
                continue
            if schedule._matches_day(candidate):
                found = _next_time_in_day(schedule, candidate.hour, candidate.minute)
                if found is not None:
                    return candidate.replace(hour=found[0], minute=found[1])
            next_day = candidate.date() + timedelta(days=1)
            candidate = datetime.combine(next_day, time(), tzinfo=UTC)
    except (OverflowError, ValueError):
        raise ValueError(f"no firing of {schedule.expression!r} before datetime.max") from None
    raise ValueError(
        f"no firing of {schedule.expression!r} within {MAX_SEARCH_YEARS} years of {start.isoformat()}"
    )


def next_fire(schedule: str | CronSchedule, after: datetime) -> datetime:
    """Return the first UTC firing strictly after ``after``.

    ``after`` must be timezone-aware; the result is in UTC with zero seconds
    and microseconds.
    """
    schedule = _coerce_schedule(schedule)
    moment = _to_utc(after, "after").replace(second=0, microsecond=0)
    try:
        start = moment + timedelta(minutes=1)
    except OverflowError:
        raise ValueError(f"no firing of {schedule.expression!r} before datetime.max") from None
    return _search(schedule, start)


def next_fires(schedule: str | CronSchedule, after: datetime, count: int) -> tuple[datetime, ...]:
    """Return the next ``count`` UTC firings strictly after ``after``, ascending."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be an int, not {type(count).__name__}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    schedule = _coerce_schedule(schedule)
    _to_utc(after, "after")
    fires: list[datetime] = []
    moment = after
    for _ in range(count):
        moment = next_fire(schedule, moment)
        fires.append(moment)
    return tuple(fires)
