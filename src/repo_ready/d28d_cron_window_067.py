"""Compare two 5-field cron schedules over a bounded UTC interval.

Pure standard library.  :func:`parse_cron` turns a classic five-field cron
expression (``minute hour day-of-month month day-of-week``) into a
:class:`CronSchedule`.  Each field accepts ``*``, single values, ranges
(``a-b``), steps (``*/n``, ``a-b/n``, ``a/n``) and comma-separated lists of
those.  Day-of-week runs from ``0`` (Sunday) to ``7`` (Sunday again).  Names
such as ``MON`` or ``JAN`` and macros such as ``@daily`` are rejected.

As in Vixie cron, when both day-of-month and day-of-week are restricted
(their field does not start with ``*``) a day matches if *either* field
matches; otherwise both must match.

:func:`compare_schedules` counts the firings of each schedule in the
half-open interval ``[start, end)`` and merges the minutes at which both
fire into contiguous :class:`OverlapWindow` objects.  Both bounds must be
timezone-aware datetimes with a zero UTC offset, and the interval may span
at most :data:`MAX_INTERVAL`.  All results are ordered chronologically, so
the output is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "MAX_INTERVAL",
    "CronSchedule",
    "CronWindowError",
    "CronWindowReport",
    "OverlapWindow",
    "compare_schedules",
    "firing_times",
    "parse_cron",
]

#: Longest interval :func:`firing_times` and :func:`compare_schedules` accept.
MAX_INTERVAL = timedelta(days=366)

_MINUTE = timedelta(minutes=1)

# (name, lowest value, highest value) for each of the five fields.
_FIELDS = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day-of-month", 1, 31),
    ("month", 1, 12),
    ("day-of-week", 0, 7),
)


class CronWindowError(ValueError):
    """Raised for a malformed cron expression or an invalid interval."""


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; each field holds the values it allows."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches(self, moment: datetime) -> bool:
        """Return whether the schedule fires at ``moment`` (seconds ignored)."""
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment)
        )

    def matches_day(self, moment: datetime) -> bool:
        """Return whether the schedule fires on the calendar day of ``moment``."""
        if moment.month not in self.months:
            return False
        dom_ok = moment.day in self.days_of_month
        dow_ok = moment.isoweekday() % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


@dataclass(frozen=True)
class OverlapWindow:
    """Consecutive minutes ``[start, end)`` at which both schedules fire."""

    start: datetime
    end: datetime
    firings: int


@dataclass(frozen=True)
class CronWindowReport:
    """Firing counts of two schedules and the windows where they coincide."""

    start: datetime
    end: datetime
    first_count: int
    second_count: int
    overlap_count: int
    overlaps: tuple[OverlapWindow, ...]


def parse_cron(expression: str) -> CronSchedule:
    """Parse a five-field cron expression, raising :class:`CronWindowError`."""
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be a str, got {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != len(_FIELDS):
        raise CronWindowError(
            f"cron expression {expression!r} must have {len(_FIELDS)} fields, got {len(fields)}"
        )
    minutes, hours, days_of_month, months, days_of_week = (
        _parse_field(text, name, low, high)
        for text, (name, low, high) in zip(fields, _FIELDS)
    )
    return CronSchedule(
        expression=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=frozenset(day % 7 for day in days_of_week),
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def firing_times(
    schedule: CronSchedule | str, start: datetime, end: datetime
) -> tuple[datetime, ...]:
    """Return every minute in ``[start, end)`` at which ``schedule`` fires."""
    schedule = _as_schedule(schedule)
    start, end = _validate_interval(start, end)
    hours = sorted(schedule.hours)
    minutes = sorted(schedule.minutes)
    times: list[datetime] = []
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    while day < end:
        if schedule.matches_day(day):
            for hour in hours:
                for minute in minutes:
                    moment = day.replace(hour=hour, minute=minute)
                    if start <= moment < end:
                        times.append(moment)
        day += timedelta(days=1)
    return tuple(times)


def compare_schedules(
    first: CronSchedule | str,
    second: CronSchedule | str,
    start: datetime,
    end: datetime,
) -> CronWindowReport:
    """Count both schedules' firings in ``[start, end)`` and their overlaps."""
    start, end = _validate_interval(start, end)
    first_times = firing_times(first, start, end)
    second_times = firing_times(second, start, end)
    shared = sorted(set(first_times).intersection(second_times))
    return CronWindowReport(
        start=start,
        end=end,
        first_count=len(first_times),
        second_count=len(second_times),
        overlap_count=len(shared),
        overlaps=_merge_windows(shared),
    )


def _merge_windows(times: list[datetime]) -> tuple[OverlapWindow, ...]:
    if not times:
        return ()
    windows: list[OverlapWindow] = []
    window_start = previous = times[0]
    count = 1
    for moment in times[1:]:
        if moment - previous == _MINUTE:
            count += 1
        else:
            windows.append(OverlapWindow(window_start, previous + _MINUTE, count))
            window_start, count = moment, 1
        previous = moment
    windows.append(OverlapWindow(window_start, previous + _MINUTE, count))
    return tuple(windows)


def _as_schedule(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def _validate_interval(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    start = _as_utc(start, "start")
    end = _as_utc(end, "end")
    if end < start:
        raise CronWindowError(f"end {end.isoformat()} is before start {start.isoformat()}")
    if end - start > MAX_INTERVAL:
        raise CronWindowError(f"interval exceeds the maximum of {MAX_INTERVAL.days} days")
    return start, end


def _as_utc(moment: datetime, label: str) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError(f"{label} must be a datetime, got {type(moment).__name__}")
    offset = moment.utcoffset()
    if offset is None:
        raise CronWindowError(f"{label} must be timezone-aware")
    if offset:
        raise CronWindowError(f"{label} must be in UTC, got offset {offset}")
    return moment.replace(tzinfo=timezone.utc)


def _parse_field(text: str, name: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for part in text.split(","):
        values.update(_parse_part(part, name, low, high))
    return frozenset(values)


def _parse_part(part: str, name: str, low: int, high: int) -> range:
    base, has_step, step_text = part.partition("/")
    step = _parse_int(step_text, name) if has_step else 1
    if step < 1:
        raise CronWindowError(f"{name} step must be at least 1 in {part!r}")
    if base == "*":
        first, last = low, high
    elif "-" in base:
        first_text, _, last_text = base.partition("-")
        first, last = _parse_int(first_text, name), _parse_int(last_text, name)
    else:
        first = _parse_int(base, name)
        last = high if has_step else first
    for value in (first, last):
        if not low <= value <= high:
            raise CronWindowError(f"{name} value {value} is outside {low}-{high}")
    if first > last:
        raise CronWindowError(f"{name} range {base!r} is reversed")
    return range(first, last + 1, step)


def _parse_int(text: str, name: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise CronWindowError(f"{name} value {text!r} is not a non-negative integer")
    return int(text)
