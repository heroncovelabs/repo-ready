"""Evaluate standard 5-field cron expressions to deterministic UTC fire times.

Pure standard library.  :func:`parse_cron` turns an expression of the form
``minute hour day-of-month month day-of-week`` into a :class:`CronSchedule`,
and :func:`next_fire` / :func:`next_fires` compute the fire times strictly
after an injected timezone-aware ``after`` datetime, always returned in UTC.

Each field is a comma-separated list of items, where an item is one of:

- ``*``: every value of the field;
- ``N``: a single value;
- ``A-B``: an inclusive range with ``A <= B``;
- ``*/S`` or ``A-B/S``: every ``S``-th value of the full or given range.

Field bounds are minute ``0-59``, hour ``0-23``, day-of-month ``1-31``,
month ``1-12`` (or ``JAN``-``DEC``) and day-of-week ``0-7`` (or ``SUN``-``SAT``,
where both ``0`` and ``7`` mean Sunday).  Names are case-insensitive.

As in classic cron, when both day-of-month and day-of-week are restricted
(neither field starts with ``*``) a day matches if it satisfies either one;
otherwise it must satisfy both.

Anything else (empty input, a wrong field count, out-of-range values,
reversed ranges, zero steps, stray characters) raises :class:`ValueError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

__all__ = [
    "CronSchedule",
    "next_fire",
    "next_fires",
    "parse_cron",
]

#: How many years ahead to search before declaring a schedule unsatisfiable.
#: Covers the longest gap between leap years (eight years) with ample margin.
SEARCH_YEARS = 28

_MONTH_NAMES = {
    name: number
    for number, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN",
         "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_WEEKDAY_NAMES = {
    name: number
    for number, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    aliases: dict[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day-of-month", 1, 31, {}),
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    _FieldSpec("day-of-week", 0, 7, _WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; every value tuple is sorted and unique.

    ``weekdays`` uses ``0`` for Sunday through ``6`` for Saturday.
    """

    expression: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days: tuple[int, ...]
    months: tuple[int, ...]
    weekdays: tuple[int, ...]
    day_restricted: bool
    weekday_restricted: bool

    def matches_date(self, day: date) -> bool:
        """Return whether the schedule fires at some time on ``day``."""
        if day.month not in self.months:
            return False
        day_ok = day.day in self.days
        # date.weekday() is Monday=0; cron counts from Sunday=0.
        weekday_ok = (day.weekday() + 1) % 7 in self.weekdays
        if self.day_restricted and self.weekday_restricted:
            return day_ok or weekday_ok
        return day_ok and weekday_ok


def _parse_value(text: str, spec: _FieldSpec) -> int:
    alias = spec.aliases.get(text.upper())
    if alias is not None:
        return alias
    if not text.isascii() or not text.isdigit():
        raise ValueError(f"invalid {spec.name} value {text!r}")
    value = int(text)
    if not spec.low <= value <= spec.high:
        raise ValueError(
            f"{spec.name} value {value} outside {spec.low}-{spec.high}"
        )
    return value


def _parse_item(item: str, spec: _FieldSpec) -> range:
    if not item:
        raise ValueError(f"empty item in {spec.name} field")
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not step_text.isascii() or not step_text.isdigit():
            raise ValueError(f"invalid {spec.name} step {step_text!r}")
        step = int(step_text)
        if step == 0:
            raise ValueError(f"{spec.name} step must be positive")
    if base == "*":
        return range(spec.low, spec.high + 1, step)
    start_text, dash, end_text = base.partition("-")
    start = _parse_value(start_text, spec)
    if not dash:
        if slash:
            raise ValueError(f"{spec.name} step needs '*' or a range: {item!r}")
        return range(start, start + 1)
    end = _parse_value(end_text, spec)
    if start > end:
        raise ValueError(f"reversed {spec.name} range {base!r}")
    return range(start, end + 1, step)


def _parse_field(field: str, spec: _FieldSpec) -> tuple[int, ...]:
    values: set[int] = set()
    for item in field.split(","):
        values.update(_parse_item(item, spec))
    return tuple(sorted(values))


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron ``expression`` into a :class:`CronSchedule`."""
    if not isinstance(expression, str):
        raise TypeError("cron expression must be a string")
    fields = expression.split()
    if not fields:
        raise ValueError("cron expression is empty")
    if len(fields) != len(_FIELDS):
        raise ValueError(
            f"cron expression needs {len(_FIELDS)} fields, got {len(fields)}"
        )
    minutes, hours, days, months, weekdays = (
        _parse_field(field, spec) for field, spec in zip(fields, _FIELDS)
    )
    return CronSchedule(
        expression=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days=days,
        months=months,
        weekdays=tuple(sorted({value % 7 for value in weekdays})),
        day_restricted=not fields[2].startswith("*"),
        weekday_restricted=not fields[4].startswith("*"),
    )


def _to_utc(after: datetime) -> datetime:
    if not isinstance(after, datetime):
        raise TypeError("after must be a datetime")
    if after.tzinfo is None or after.utcoffset() is None:
        raise ValueError("after must be timezone-aware")
    return after.astimezone(timezone.utc)


def _first_at_least(values: tuple[int, ...], floor: int) -> int | None:
    return next((value for value in values if value >= floor), None)


def _next_in_day(
    schedule: CronSchedule, day: date, earliest: time
) -> datetime | None:
    for hour in schedule.hours:
        if hour < earliest.hour:
            continue
        floor = earliest.minute if hour == earliest.hour else 0
        minute = _first_at_least(schedule.minutes, floor)
        if minute is not None:
            return datetime.combine(day, time(hour, minute), tzinfo=timezone.utc)
    return None


def _next_month_start(day: date) -> date:
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)


def _resolve(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def next_fire(schedule: CronSchedule | str, after: datetime) -> datetime:
    """Return the first UTC fire time of ``schedule`` strictly after ``after``.

    Raises :class:`ValueError` if the schedule never fires within
    :data:`SEARCH_YEARS` years (for example ``0 0 30 2 *``) or the result
    would fall beyond the supported datetime range.
    """
    cron = _resolve(schedule)
    start = _to_utc(after).replace(second=0, microsecond=0, tzinfo=None)
    try:
        start += timedelta(minutes=1)
    except OverflowError:
        raise ValueError("no fire time within the supported range") from None
    day, earliest = start.date(), start.time()
    last_year = min(day.year + SEARCH_YEARS, datetime.max.year)
    while day.year <= last_year:
        if day.month not in cron.months:
            if day.year == datetime.max.year and day.month == 12:
                break
            day, earliest = _next_month_start(day), time()
            continue
        if cron.matches_date(day):
            found = _next_in_day(cron, day, earliest)
            if found is not None:
                return found
        if day == date.max:
            break
        day, earliest = day + timedelta(days=1), time()
    raise ValueError(f"cron expression {cron.expression!r} never fires")


def next_fires(
    schedule: CronSchedule | str, after: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` UTC fire times strictly after ``after``."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an integer")
    if count < 0:
        raise ValueError("count must not be negative")
    cron = _resolve(schedule)
    fires: list[datetime] = []
    current = _to_utc(after)
    for _ in range(count):
        current = next_fire(cron, current)
        fires.append(current)
    return fires
