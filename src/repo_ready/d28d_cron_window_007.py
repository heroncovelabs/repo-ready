"""Count cron firings and find overlap windows between two 5-field schedules.

Pure standard library.  A schedule is a classic five-field cron expression::

    minute hour day-of-month month day-of-week

Each field accepts ``*``, single values, ``a-b`` ranges, comma lists of those,
and ``/n`` steps (``*/15``, ``1-30/5``).  Ranges are: minute 0-59, hour 0-23,
day-of-month 1-31, month 1-12, day-of-week 0-7 (0 and 7 are both Sunday).

Day matching follows the usual cron rule: when both day-of-month and
day-of-week are restricted (not ``*``), a day matches if either field matches;
otherwise the restricted one (or both, when both are ``*``) must match.

All instants are timezone-aware UTC datetimes with minute resolution.  An
interval is half-open: ``start <= t < end``.  Intervals may not be empty or
reversed and may span at most :data:`MAX_SPAN_DAYS` days, which keeps the
enumeration bounded.

Public API:

- :func:`parse_cron` -> :class:`CronSchedule`
- :func:`firing_times` -> sorted list of firing datetimes
- :func:`count_firings` -> number of firings
- :func:`overlap_windows` -> sorted :class:`OverlapWindow` list where both
  schedules fire in the same minute; adjacent minutes are merged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

__all__ = [
    "MAX_SPAN_DAYS",
    "CronSchedule",
    "OverlapWindow",
    "count_firings",
    "firing_times",
    "overlap_windows",
    "parse_cron",
]

MAX_SPAN_DAYS = 366

# (name, low, high) for each of the five fields, in cron order.
_FIELD_BOUNDS = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day-of-month", 1, 31),
    ("month", 1, 12),
    ("day-of-week", 0, 7),
)
_ONE_MINUTE = timedelta(minutes=1)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression: the allowed values of each field.

    ``dom_star`` and ``dow_star`` record whether the day-of-month and
    day-of-week fields were written as ``*``.  ``days_of_week`` is normalised
    so that Sunday is always 0 (a written 7 becomes 0).
    """

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_star: bool
    dow_star: bool


@dataclass(frozen=True)
class OverlapWindow:
    """A maximal run of consecutive minutes in which both schedules fire.

    ``start`` is inclusive and ``end`` exclusive; ``firings`` is the number of
    coinciding minutes inside the window (equal to the window length in
    minutes, since every minute of a run coincides).
    """

    start: datetime
    end: datetime
    firings: int


def _parse_values(text: str, field: str, low: int, high: int) -> tuple[set[int], bool]:
    """Return the values selected by one field and whether it was ``*``."""
    if not text:
        raise ValueError(f"{field} field is empty")
    values: set[int] = set()
    for part in text.split(","):
        if not part:
            raise ValueError(f"{field} field has an empty list item: {text!r}")
        base, sep, step_text = part.partition("/")
        if sep:
            if not step_text.isdigit() or int(step_text) < 1:
                raise ValueError(f"{field} step must be a positive integer: {part!r}")
            step = int(step_text)
        else:
            step = 1
        if base == "*":
            first, last = low, high
        elif "-" in base:
            left, _sep, right = base.partition("-")
            first, last = _number(left, field, low, high), _number(right, field, low, high)
            if first > last:
                raise ValueError(f"{field} range is reversed: {base!r}")
        else:
            first = _number(base, field, low, high)
            last = high if step_text else first
        values.update(range(first, last + 1, step))
    return values, text == "*"


def _number(text: str, field: str, low: int, high: int) -> int:
    if not text.isdigit():
        raise ValueError(f"{field} value must be a number: {text!r}")
    value = int(text)
    if not low <= value <= high:
        raise ValueError(f"{field} value {value} is outside {low}-{high}")
    return value


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression, raising :class:`ValueError` if malformed."""
    if not isinstance(expression, str):
        raise ValueError(f"cron expression must be a string, got {expression!r}")
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError(f"cron expression needs 5 fields, got {len(fields)}: {expression!r}")
    parsed = [
        _parse_values(text, name, low, high)
        for text, (name, low, high) in zip(fields, _FIELD_BOUNDS)
    ]
    minutes, _ = parsed[0]
    hours, _ = parsed[1]
    dom, dom_star = parsed[2]
    months, _ = parsed[3]
    dow, dow_star = parsed[4]
    dow = {0 if d == 7 else d for d in dow}
    return CronSchedule(
        expression=expression,
        minutes=frozenset(minutes),
        hours=frozenset(hours),
        days_of_month=frozenset(dom),
        months=frozenset(months),
        days_of_week=frozenset(dow),
        dom_star=dom_star,
        dow_star=dow_star,
    )


def _day_matches(schedule: CronSchedule, day: datetime) -> bool:
    if day.month not in schedule.months:
        return False
    dom_ok = day.day in schedule.days_of_month
    # Python: Monday=0 .. Sunday=6; cron: Sunday=0 .. Saturday=6.
    dow_ok = (day.weekday() + 1) % 7 in schedule.days_of_week
    if schedule.dom_star and schedule.dow_star:
        return True
    if schedule.dom_star:
        return dow_ok
    if schedule.dow_star:
        return dom_ok
    return dom_ok or dow_ok


def _check_interval(start: datetime, end: datetime) -> None:
    for label, value in (("start", start), ("end", end)):
        if not isinstance(value, datetime):
            raise ValueError(f"{label} must be a datetime, got {value!r}")
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError(f"{label} must be a timezone-aware UTC datetime")
    if start >= end:
        raise ValueError("interval must be non-empty: start must be before end")
    if end - start > timedelta(days=MAX_SPAN_DAYS):
        raise ValueError(f"interval may span at most {MAX_SPAN_DAYS} days")


def _minute_floor(moment: datetime) -> datetime:
    return moment.replace(second=0, microsecond=0)


def firing_times(schedule: CronSchedule, start: datetime, end: datetime) -> list[datetime]:
    """Return the UTC minutes in ``[start, end)`` at which ``schedule`` fires.

    The first candidate is the first whole minute at or after ``start``.
    """
    if not isinstance(schedule, CronSchedule):
        raise ValueError("schedule must be a CronSchedule")
    _check_interval(start, end)
    limit = end
    current = _minute_floor(start)
    if current < start:
        current += _ONE_MINUTE
    firings: list[datetime] = []
    while current < limit:
        if (
            current.month in schedule.months
            and current.hour in schedule.hours
            and current.minute in schedule.minutes
            and _day_matches(schedule, current)
        ):
            firings.append(current)
        current += _ONE_MINUTE
    return firings


def count_firings(schedule: CronSchedule, start: datetime, end: datetime) -> int:
    """Return how many times ``schedule`` fires in ``[start, end)``."""
    return len(firing_times(schedule, start, end))


def overlap_windows(
    first: CronSchedule, second: CronSchedule, start: datetime, end: datetime
) -> list[OverlapWindow]:
    """Return the maximal runs of minutes in ``[start, end)`` where both fire.

    Consecutive coinciding minutes are merged into one window.  An empty list
    means the schedules never fire together in the interval.
    """
    shared = sorted(
        set(firing_times(first, start, end)) & set(firing_times(second, start, end))
    )
    windows: list[OverlapWindow] = []
    run_start: datetime | None = None
    previous: datetime | None = None
    count = 0
    for moment in shared:
        if run_start is not None and previous is not None and moment - previous == _ONE_MINUTE:
            count += 1
        else:
            if run_start is not None and previous is not None:
                windows.append(OverlapWindow(run_start, previous + _ONE_MINUTE, count))
            run_start = moment
            count = 1
        previous = moment
    if run_start is not None and previous is not None:
        windows.append(OverlapWindow(run_start, previous + _ONE_MINUTE, count))
    return windows
