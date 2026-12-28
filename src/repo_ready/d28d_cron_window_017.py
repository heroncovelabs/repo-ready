"""Firing counts and overlap windows for two 5-field cron schedules (variant d28d-017).

Schedules use the classic numeric cron syntax ``minute hour day-of-month month
day-of-week``. Each field accepts ``*``, single values, ranges ``a-b``, steps
``*/s``, ``a-b/s`` or ``a/s`` and comma-separated lists of those. Day-of-week
accepts 0-7, where both 0 and 7 mean Sunday. As in Vixie cron, when both
day-of-month and day-of-week are restricted (do not start with ``*``) a day
matches if *either* field matches.

Firings are evaluated at whole-minute UTC instants ``t`` with
``start <= t < end``. Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterator

MAX_INTERVAL = timedelta(days=366)

_MINUTE = timedelta(minutes=1)
_DAY = timedelta(days=1)

# (name, lowest value, highest value) for each cron field, in order.
_FIELDS: tuple[tuple[str, int, int], ...] = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day-of-month", 1, 31),
    ("month", 1, 12),
    ("day-of-week", 0, 7),
)


class CronWindowError(ValueError):
    """Raised for malformed cron expressions or invalid intervals."""


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; day-of-week uses 0=Sunday .. 6=Saturday."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, moment: datetime) -> bool:
        """Return True if the schedule may fire on ``moment``'s calendar day."""
        if moment.month not in self.months:
            return False
        dom_ok = moment.day in self.days_of_month
        dow_ok = (moment.isoweekday() % 7) in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Return True if the schedule fires at ``moment``'s minute."""
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment)
        )


@dataclass(frozen=True)
class OverlapWindow:
    """A maximal run of consecutive minutes on which both schedules fire.

    ``end`` is exclusive: the last shared firing is ``end - 1 minute``.
    """

    start: datetime
    end: datetime

    @property
    def firings(self) -> int:
        return (self.end - self.start) // _MINUTE


@dataclass(frozen=True)
class CronWindowReport:
    """Firing statistics for two schedules over ``[start, end)``."""

    start: datetime
    end: datetime
    count_a: int
    count_b: int
    overlap_count: int
    windows: tuple[OverlapWindow, ...]


def _parse_int(text: str, field: str, expression: str) -> int:
    if not text or not text.isascii() or not text.isdigit():
        raise CronWindowError(
            f"invalid number {text!r} in {field} field of {expression!r}"
        )
    return int(text)


def _parse_field(text: str, index: int, expression: str) -> frozenset[int]:
    field, low, high = _FIELDS[index]
    values: set[int] = set()
    for part in text.split(","):
        base, slash, step_text = part.partition("/")
        step = 1
        if slash:
            step = _parse_int(step_text, field, expression)
            if step < 1:
                raise CronWindowError(
                    f"step must be >= 1 in {field} field of {expression!r}"
                )
        if base == "*":
            first, last = low, high
        elif "-" in base:
            first_text, _, last_text = base.partition("-")
            first = _parse_int(first_text, field, expression)
            last = _parse_int(last_text, field, expression)
        else:
            first = _parse_int(base, field, expression)
            last = high if slash else first
        if not low <= first <= high or not low <= last <= high:
            raise CronWindowError(
                f"{field} value out of range {low}-{high} in {expression!r}"
            )
        if first > last:
            raise CronWindowError(
                f"descending range {base!r} in {field} field of {expression!r}"
            )
        values.update(range(first, last + 1, step))
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field numeric cron expression into a :class:`CronSchedule`."""
    if not isinstance(expression, str):
        raise CronWindowError(
            f"cron expression must be a string, got {type(expression).__name__}"
        )
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise CronWindowError(
            f"cron expression must have 5 fields, got {len(parts)}: {expression!r}"
        )
    minutes, hours, dom, months, dow = (
        _parse_field(text, index, expression) for index, text in enumerate(parts)
    )
    return CronSchedule(
        expression=expression,
        minutes=minutes,
        hours=hours,
        days_of_month=dom,
        months=months,
        days_of_week=frozenset(day % 7 for day in dow),
        dom_restricted=not parts[2].startswith("*"),
        dow_restricted=not parts[4].startswith("*"),
    )


def _check_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise CronWindowError(f"{name} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise CronWindowError(f"{name} must be timezone-aware UTC")
    if offset != timedelta(0):
        raise CronWindowError(f"{name} must be in UTC, got offset {offset}")
    return value.astimezone(timezone.utc)


def _validate_interval(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    start = _check_utc(start, "start")
    end = _check_utc(end, "end")
    if end < start:
        raise CronWindowError("end must not be before start")
    if end - start > MAX_INTERVAL:
        raise CronWindowError(f"interval exceeds maximum of {MAX_INTERVAL.days} days")
    return start, end


def _coerce(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def _iter_valid(
    schedule: CronSchedule, start: datetime, end: datetime
) -> Iterator[datetime]:
    first = start.replace(second=0, microsecond=0)
    if first < start:
        first += _MINUTE
    day = first.replace(hour=0, minute=0)
    hours = sorted(schedule.hours)
    minutes = sorted(schedule.minutes)
    while day < end:
        if schedule.matches_day(day):
            for hour in hours:
                for minute in minutes:
                    moment = day.replace(hour=hour, minute=minute)
                    if moment >= end:
                        return
                    if moment >= first:
                        yield moment
        day += _DAY


def iter_firings(
    schedule: CronSchedule | str, start: datetime, end: datetime
) -> Iterator[datetime]:
    """Yield firing instants of ``schedule`` in ``[start, end)``, ascending."""
    schedule = _coerce(schedule)
    start, end = _validate_interval(start, end)
    return _iter_valid(schedule, start, end)


def _group_windows(shared: list[datetime]) -> tuple[OverlapWindow, ...]:
    windows: list[OverlapWindow] = []
    for moment in shared:
        if windows and windows[-1].end == moment:
            windows[-1] = OverlapWindow(windows[-1].start, moment + _MINUTE)
        else:
            windows.append(OverlapWindow(moment, moment + _MINUTE))
    return tuple(windows)


def compute_cron_window(
    schedule_a: CronSchedule | str,
    schedule_b: CronSchedule | str,
    start: datetime,
    end: datetime,
) -> CronWindowReport:
    """Count firings of both schedules and their shared windows in ``[start, end)``.

    Intervals must be UTC-aware and at most :data:`MAX_INTERVAL` long.
    """
    first = _coerce(schedule_a)
    second = _coerce(schedule_b)
    start, end = _validate_interval(start, end)
    firings_a = list(_iter_valid(first, start, end))
    firings_b = set(_iter_valid(second, start, end))
    shared = [moment for moment in firings_a if moment in firings_b]
    return CronWindowReport(
        start=start,
        end=end,
        count_a=len(firings_a),
        count_b=len(firings_b),
        overlap_count=len(shared),
        windows=_group_windows(shared),
    )
