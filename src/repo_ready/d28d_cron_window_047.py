"""Count cron firings and find overlaps between two 5-field cron schedules.

Pure standard library.  A schedule is a classic 5-field cron expression::

    minute hour day-of-month month day-of-week

Each field accepts ``*``, single values, comma lists, ``a-b`` ranges and
``/step`` suffixes (``*/15``, ``5-30/5``, ``10/20``).  Day-of-week runs 0-7
where both 0 and 7 mean Sunday.  Month and weekday names are not supported.

When both day-of-month and day-of-week are restricted (do not start with
``*``), a day matches if either field matches, as in classic cron.

All datetimes must be timezone-aware UTC.  Intervals are half-open
``[start, end)``: a schedule fires at minute ``t`` when ``start <= t < end``.
A ``start`` with seconds is rounded up to the next whole minute.  Intervals
must satisfy ``start < end`` and span at most :data:`MAX_SPAN_DAYS` days.

Results are always in chronological order.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "MAX_SPAN_DAYS",
    "CronSchedule",
    "CronWindowReport",
    "parse_cron",
    "firing_times",
    "count_firings",
    "overlap_report",
]

MAX_SPAN_DAYS = 366

_MINUTE = timedelta(minutes=1)
_HOUR = timedelta(hours=1)
_DAY = timedelta(days=1)
_FIELD_NAMES = ("minute", "hour", "day-of-month", "month", "day-of-week")
_BOUNDS = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; ``days_of_week`` uses 0-6 with Sunday = 0."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool


@dataclass(frozen=True)
class CronWindowReport:
    """Firing counts and the minutes at which both schedules fire."""

    start: datetime
    end: datetime
    count_a: int
    count_b: int
    overlap_count: int
    overlaps: tuple[datetime, ...]


def _to_int(text: str, field: str) -> int:
    if not text or not all("0" <= ch <= "9" for ch in text):
        raise ValueError(f"{field} field has a non-numeric value: {text!r}")
    return int(text)


def _parse_field(text: str, index: int) -> frozenset[int]:
    name = _FIELD_NAMES[index]
    low, high = _BOUNDS[index]
    if not text:
        raise ValueError(f"{name} field is empty")
    values: set[int] = set()
    for part in text.split(","):
        if not part:
            raise ValueError(f"{name} field has an empty list item: {text!r}")
        base, has_step, step_text = part.partition("/")
        step = 1
        if has_step:
            step = _to_int(step_text, name)
            if step < 1:
                raise ValueError(f"{name} step must be at least 1: {part!r}")
        if base == "*":
            lo, hi = low, high
        else:
            left, has_range, right = base.partition("-")
            lo = _to_int(left, name)
            if has_range:
                hi = _to_int(right, name)
            elif has_step:
                hi = high
            else:
                hi = lo
        if lo > hi:
            raise ValueError(f"{name} range is reversed: {part!r}")
        if lo < low or hi > high:
            raise ValueError(f"{name} value out of range {low}-{high}: {part!r}")
        values.update(range(lo, hi + 1, step))
    if index == 4:
        values = {0 if v == 7 else v for v in values}
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression, raising :class:`ValueError` if malformed."""
    if not isinstance(expression, str):
        raise ValueError(f"cron expression must be a string, got {expression!r}")
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError(f"cron expression must have 5 fields, got {len(fields)}: {expression!r}")
    minutes, hours, doms, months, dows = (_parse_field(f, i) for i, f in enumerate(fields))
    return CronSchedule(
        expression=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=dows,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _coerce_schedule(value: CronSchedule | str) -> CronSchedule:
    if isinstance(value, CronSchedule):
        return value
    if isinstance(value, str):
        return parse_cron(value)
    raise ValueError(f"schedule must be a cron string or CronSchedule, got {value!r}")


def _check_utc(value: datetime, label: str) -> None:
    if not isinstance(value, datetime):
        raise ValueError(f"{label} must be a datetime, got {value!r}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{label} must be timezone-aware UTC, got a naive datetime")
    if offset != timedelta(0):
        raise ValueError(f"{label} must be in UTC, got offset {offset}")


def _window(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    _check_utc(start, "start")
    _check_utc(end, "end")
    if start >= end:
        raise ValueError("start must be strictly before end")
    if end - start > timedelta(days=MAX_SPAN_DAYS):
        raise ValueError(f"interval must span at most {MAX_SPAN_DAYS} days")
    first = start.replace(second=0, microsecond=0)
    if first != start:
        first += _MINUTE
    return first, end


def _day_matches(schedule: CronSchedule, moment: datetime) -> bool:
    if moment.month not in schedule.months:
        return False
    dom_ok = moment.day in schedule.days_of_month
    dow_ok = (moment.isoweekday() % 7) in schedule.days_of_week
    if schedule.dom_restricted and schedule.dow_restricted:
        return dom_ok or dow_ok
    return dom_ok and dow_ok


def firing_times(schedule: CronSchedule | str, start: datetime, end: datetime) -> list[datetime]:
    """Return every UTC minute in ``[start, end)`` at which ``schedule`` fires."""
    sched = _coerce_schedule(schedule)
    current, stop = _window(start, end)
    fired: list[datetime] = []
    while current < stop:
        if not _day_matches(sched, current):
            current = current.replace(hour=0, minute=0) + _DAY
        elif current.hour not in sched.hours:
            current = current.replace(minute=0) + _HOUR
        elif current.minute not in sched.minutes:
            current += _MINUTE
        else:
            fired.append(current)
            current += _MINUTE
    return fired


def count_firings(schedule: CronSchedule | str, start: datetime, end: datetime) -> int:
    """Return how many times ``schedule`` fires in ``[start, end)``."""
    return len(firing_times(schedule, start, end))


def overlap_report(
    first: CronSchedule | str,
    second: CronSchedule | str,
    start: datetime,
    end: datetime,
) -> CronWindowReport:
    """Compare two schedules over ``[start, end)``.

    ``overlaps`` lists the UTC minutes at which both schedules fire.
    """
    times_a = firing_times(first, start, end)
    times_b = firing_times(second, start, end)
    set_b = set(times_b)
    shared = tuple(t for t in times_a if t in set_b)
    window_start, window_end = _window(start, end)
    return CronWindowReport(
        start=window_start,
        end=window_end,
        count_a=len(times_a),
        count_b=len(times_b),
        overlap_count=len(shared),
        overlaps=shared,
    )
