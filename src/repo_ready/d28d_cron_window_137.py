"""Firing counts and overlap windows for two 5-field cron schedules (variant d28d-137).

Expressions use the classic ``minute hour day-of-month month day-of-week``
layout.  Each field accepts ``*``, single values, ``a-b`` ranges, ``/step``
suffixes on ``*``, ranges or single values (``n/s`` means ``n-max/s``), and
comma-separated lists of those terms.  Only numeric values are accepted;
day-of-week ``7`` is an alias for Sunday (``0``).  As in Vixie cron, when both
day-of-month and day-of-week are restricted a day matches if *either* field
matches.

All instants are timezone-aware UTC datetimes.  Intervals are half-open
``[start, end)`` and limited to :data:`MAX_SPAN` so work stays bounded.
Firing times are produced in ascending order, so every result is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

MAX_SPAN = timedelta(days=366)

_ONE_MINUTE = timedelta(minutes=1)
_FIELD_NAMES = ("minute", "hour", "day-of-month", "month", "day-of-week")
_FIELD_BOUNDS = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))


class CronWindowError(ValueError):
    """Raised for malformed cron expressions or invalid intervals."""


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; day-of-week uses 0 = Sunday ... 6 = Saturday."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    day_of_month_restricted: bool
    day_of_week_restricted: bool

    def matches(self, moment: datetime) -> bool:
        """Return whether the schedule fires at ``moment`` (seconds ignored)."""
        _require_utc(moment, "moment")
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )

    def matches_day(self, day: date) -> bool:
        """Return whether the schedule fires on calendar ``day``."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = day.isoweekday() % 7 in self.days_of_week
        if self.day_of_month_restricted and self.day_of_week_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


@dataclass(frozen=True)
class OverlapWindow:
    """A run of consecutive minutes where both schedules fire; ``end`` is exclusive."""

    start: datetime
    end: datetime

    @property
    def minutes(self) -> int:
        return (self.end - self.start) // _ONE_MINUTE


@dataclass(frozen=True)
class CronWindowReport:
    """Comparison of two schedules over ``[start, end)``."""

    start: datetime
    end: datetime
    first_count: int
    second_count: int
    overlap_count: int
    windows: tuple[OverlapWindow, ...]


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression, raising :class:`CronWindowError` if malformed."""
    if not isinstance(expression, str):
        raise CronWindowError(
            f"cron expression must be a string, got {type(expression).__name__}"
        )
    fields = expression.split()
    if len(fields) != 5:
        raise CronWindowError(
            f"cron expression must have 5 fields, got {len(fields)}: {expression!r}"
        )
    values = [
        _parse_field(text, name, low, high)
        for text, name, (low, high) in zip(fields, _FIELD_NAMES, _FIELD_BOUNDS)
    ]
    days_of_week = frozenset(day % 7 for day in values[4])
    return CronSchedule(
        expression=" ".join(fields),
        minutes=values[0],
        hours=values[1],
        days_of_month=values[2],
        months=values[3],
        days_of_week=days_of_week,
        day_of_month_restricted=not fields[2].startswith("*"),
        day_of_week_restricted=not fields[4].startswith("*"),
    )


def firing_times(
    schedule: CronSchedule | str, start: datetime, end: datetime
) -> tuple[datetime, ...]:
    """Return every firing instant of ``schedule`` in ``[start, end)``, ascending."""
    parsed = _coerce(schedule)
    _validate_interval(start, end)
    first = _ceil_minute(start)
    hours = sorted(parsed.hours)
    minutes = sorted(parsed.minutes)
    times: list[datetime] = []
    day = first.date()
    while day <= end.date():
        if parsed.matches_day(day):
            for hour in hours:
                for minute in minutes:
                    moment = datetime(
                        day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc
                    )
                    if first <= moment < end:
                        times.append(moment)
        day += timedelta(days=1)
    return tuple(times)


def compare_schedules(
    first: CronSchedule | str,
    second: CronSchedule | str,
    start: datetime,
    end: datetime,
) -> CronWindowReport:
    """Count firings of both schedules and group their shared minutes into windows."""
    first_times = firing_times(first, start, end)
    second_times = firing_times(second, start, end)
    shared = sorted(set(first_times).intersection(second_times))
    return CronWindowReport(
        start=start,
        end=end,
        first_count=len(first_times),
        second_count=len(second_times),
        overlap_count=len(shared),
        windows=_group_windows(shared),
    )


def _parse_field(text: str, name: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for term in text.split(","):
        if not term:
            raise CronWindowError(f"empty term in {name} field: {text!r}")
        values.update(_parse_term(term, name, low, high))
    return frozenset(values)


def _parse_term(term: str, name: str, low: int, high: int) -> range:
    base, slash, step_text = term.partition("/")
    step = _parse_int(step_text, name) if slash else 1
    if step < 1:
        raise CronWindowError(f"step must be positive in {name} field: {term!r}")
    if base == "*":
        first, last = low, high
    elif "-" in base:
        first_text, _, last_text = base.partition("-")
        first = _parse_int(first_text, name)
        last = _parse_int(last_text, name)
    else:
        first = _parse_int(base, name)
        last = high if slash else first
    for value in (first, last):
        if not low <= value <= high:
            raise CronWindowError(
                f"{name} value {value} outside {low}-{high}: {term!r}"
            )
    if first > last:
        raise CronWindowError(f"reversed range in {name} field: {term!r}")
    return range(first, last + 1, step)


def _parse_int(text: str, name: str) -> int:
    if not text.isascii() or not text.isdigit():
        raise CronWindowError(f"invalid number {text!r} in {name} field")
    return int(text)


def _coerce(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def _require_utc(moment: datetime, label: str) -> None:
    if not isinstance(moment, datetime):
        raise CronWindowError(f"{label} must be a datetime, got {type(moment).__name__}")
    if moment.tzinfo is None or moment.utcoffset() != timedelta(0):
        raise CronWindowError(f"{label} must be a timezone-aware UTC datetime")


def _validate_interval(start: datetime, end: datetime) -> None:
    _require_utc(start, "start")
    _require_utc(end, "end")
    if end < start:
        raise CronWindowError("end must not be earlier than start")
    if end - start > MAX_SPAN:
        raise CronWindowError(f"interval exceeds maximum span of {MAX_SPAN.days} days")


def _ceil_minute(moment: datetime) -> datetime:
    floored = moment.replace(second=0, microsecond=0)
    return floored if floored == moment else floored + _ONE_MINUTE


def _group_windows(times: list[datetime]) -> tuple[OverlapWindow, ...]:
    windows: list[OverlapWindow] = []
    for moment in times:
        if windows and windows[-1].end == moment:
            windows[-1] = OverlapWindow(windows[-1].start, moment + _ONE_MINUTE)
        else:
            windows.append(OverlapWindow(moment, moment + _ONE_MINUTE))
    return tuple(windows)
