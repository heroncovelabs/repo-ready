"""Compare two 5-field cron schedules over a bounded UTC interval.

Pure standard library.  :func:`parse_cron` turns an expression with the five
classic fields ``minute hour day-of-month month day-of-week`` into a
:class:`CronSchedule`.  Each field accepts ``*``, a number ``n``, a range
``a-b``, a step ``*/s``, ``a/s`` or ``a-b/s`` and comma-separated lists of
those; month and weekday names are not supported.  Weekdays run ``0``-``7``
where both ``0`` and ``7`` mean Sunday.

As in Vixie cron, when both day-of-month and day-of-week are restricted (do
not start with ``*``) a day matches if *either* field matches; otherwise both
must match.

:func:`compute_cron_window` counts the firings of both schedules inside the
half-open interval ``[start, end)`` and groups the minutes at which both fire
into :class:`OverlapWindow` runs of consecutive minutes, in chronological
order.  Interval bounds must be timezone-aware UTC datetimes aligned to whole
minutes, and the interval may span at most :data:`MAX_INTERVAL`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone

__all__ = [
    "MAX_INTERVAL",
    "CronSchedule",
    "CronWindowReport",
    "OverlapWindow",
    "compute_cron_window",
    "firing_times",
    "parse_cron",
]

#: Longest interval :func:`compute_cron_window` accepts.
MAX_INTERVAL = timedelta(days=366)

_MINUTE = timedelta(minutes=1)
_DAY = timedelta(days=1)

# (name, lowest, highest) for each field, in expression order.
_FIELDS = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day-of-month", 1, 31),
    ("month", 1, 12),
    ("day-of-week", 0, 7),
)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; each field holds its sorted allowed values."""

    expression: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    day_of_month_restricted: bool
    day_of_week_restricted: bool

    def matches_day(self, day: datetime) -> bool:
        """Return whether the schedule fires on the calendar day of ``day``."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = day.isoweekday() % 7 in self.days_of_week
        if self.day_of_month_restricted and self.day_of_week_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Return whether the schedule fires at the minute of ``moment``."""
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment)
        )


@dataclass(frozen=True)
class OverlapWindow:
    """A run of consecutive minutes at which both schedules fire.

    ``end`` is exclusive: one minute after the last shared firing.
    """

    start: datetime
    end: datetime
    firings: int


@dataclass(frozen=True)
class CronWindowReport:
    """Firing counts and shared windows for two schedules over ``[start, end)``."""

    start: datetime
    end: datetime
    first_count: int
    second_count: int
    overlaps: tuple[OverlapWindow, ...]

    @property
    def overlap_count(self) -> int:
        """Number of minutes at which both schedules fire."""
        return sum(window.firings for window in self.overlaps)


def _parse_number(text: str, field: str, low: int, high: int) -> int:
    if not text or not text.isascii() or not text.isdigit():
        raise ValueError(f"invalid {field} value {text!r}")
    value = int(text)
    if not low <= value <= high:
        raise ValueError(f"{field} value {value} outside {low}-{high}")
    return value


def _parse_field(text: str, field: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        base, slash, step_text = item.partition("/")
        step = 1
        if slash:
            step = _parse_number(step_text, field, 1, high - low + 1)
        if base == "*":
            first, last = low, high
        elif "-" in base:
            first_text, _, last_text = base.partition("-")
            first = _parse_number(first_text, field, low, high)
            last = _parse_number(last_text, field, low, high)
            if first > last:
                raise ValueError(f"{field} range {base!r} is reversed")
        else:
            first = _parse_number(base, field, low, high)
            last = high if slash else first
        values.update(range(first, last + 1, step))
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression, raising ``ValueError`` if malformed."""
    if not isinstance(expression, str):
        raise TypeError("cron expression must be a string")
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise ValueError(
            f"cron expression must have {len(_FIELDS)} fields, got {len(parts)}"
        )
    minutes, hours, doms, months, dows = (
        _parse_field(part, name, low, high)
        for part, (name, low, high) in zip(parts, _FIELDS)
    )
    if 7 in dows:
        dows = (dows - {7}) | {0}
    return CronSchedule(
        expression=" ".join(parts),
        minutes=tuple(sorted(minutes)),
        hours=tuple(sorted(hours)),
        days_of_month=tuple(sorted(doms)),
        months=tuple(sorted(months)),
        days_of_week=tuple(sorted(dows)),
        day_of_month_restricted=not parts[2].startswith("*"),
        day_of_week_restricted=not parts[4].startswith("*"),
    )


def _coerce_schedule(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def _check_bound(name: str, value: datetime) -> None:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be a timezone-aware UTC datetime")
    if value.second or value.microsecond:
        raise ValueError(f"{name} must be aligned to a whole minute")


def _check_interval(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    _check_bound("start", start)
    _check_bound("end", end)
    start = start.astimezone(timezone.utc)
    end = end.astimezone(timezone.utc)
    if end < start:
        raise ValueError("end must not be before start")
    if end - start > MAX_INTERVAL:
        raise ValueError(f"interval must not exceed {MAX_INTERVAL.days} days")
    return start, end


def _iter_firings(
    schedule: CronSchedule, start: datetime, end: datetime
) -> Iterator[datetime]:
    day = datetime.combine(start.date(), time(), tzinfo=timezone.utc)
    while day < end:
        if schedule.matches_day(day):
            for hour in schedule.hours:
                for minute in schedule.minutes:
                    moment = day.replace(hour=hour, minute=minute)
                    if start <= moment < end:
                        yield moment
        day += _DAY


def firing_times(
    schedule: CronSchedule | str, start: datetime, end: datetime
) -> tuple[datetime, ...]:
    """Return every firing of ``schedule`` in ``[start, end)``, oldest first."""
    start, end = _check_interval(start, end)
    return tuple(_iter_firings(_coerce_schedule(schedule), start, end))


def _group_runs(moments: list[datetime]) -> tuple[OverlapWindow, ...]:
    """Group sorted minutes into windows of consecutive minutes."""
    runs: list[list[datetime]] = []
    for moment in moments:
        if runs and moment - runs[-1][-1] == _MINUTE:
            runs[-1].append(moment)
        else:
            runs.append([moment])
    return tuple(OverlapWindow(run[0], run[-1] + _MINUTE, len(run)) for run in runs)


def compute_cron_window(
    first: CronSchedule | str,
    second: CronSchedule | str,
    start: datetime,
    end: datetime,
) -> CronWindowReport:
    """Count firings of both schedules and their shared windows in ``[start, end)``."""
    first_schedule = _coerce_schedule(first)
    second_schedule = _coerce_schedule(second)
    start, end = _check_interval(start, end)
    first_times = tuple(_iter_firings(first_schedule, start, end))
    second_times = tuple(_iter_firings(second_schedule, start, end))
    shared = sorted(set(first_times) & set(second_times))
    return CronWindowReport(
        start=start,
        end=end,
        first_count=len(first_times),
        second_count=len(second_times),
        overlaps=_group_runs(shared),
    )
