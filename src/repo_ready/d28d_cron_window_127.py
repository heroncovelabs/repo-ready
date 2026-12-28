"""Compare two 5-field cron schedules over a bounded UTC interval.

Pure standard library.  :func:`parse_cron` turns an expression such as
``"*/15 9-17 * * 1-5"`` into a :class:`CronSchedule`; each field accepts
``*``, a number, a range ``a-b``, a step ``*/s``, ``a-b/s`` or ``a/s`` and
comma-separated lists of those.  Names (``MON``, ``JAN``) and macros
(``@daily``) are rejected.  Day of week runs 0-7 where both 0 and 7 mean
Sunday.  As in Vixie cron, when both day of month and day of week are
restricted (do not start with ``*``) a day matches if *either* field does.

:func:`compare_cron_window` counts the firings of both schedules in the
half-open interval ``[start, end)`` and reports the minutes on which both
fire, merged into contiguous :class:`OverlapWindow` runs.  The bounds must be
timezone-aware UTC datetimes no more than :data:`MAX_SPAN` apart.  All output
is ordered chronologically, so results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone

__all__ = [
    "MAX_SPAN",
    "CronSchedule",
    "CronWindowReport",
    "OverlapWindow",
    "compare_cron_window",
    "firing_times",
    "parse_cron",
]

#: Longest interval accepted by :func:`firing_times` and friends.
MAX_SPAN = timedelta(days=366)

_MINUTE = timedelta(minutes=1)

# (name, lowest, highest) for each of the five fields, in order.
_FIELDS = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day of month", 1, 31),
    ("month", 1, 12),
    ("day of week", 0, 7),
)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; each field is the set of allowed values."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, moment: datetime) -> bool:
        """Return whether the schedule may fire on the calendar day of ``moment``."""
        if moment.month not in self.months:
            return False
        dom_ok = moment.day in self.days_of_month
        # datetime.weekday(): Monday is 0; cron: Sunday is 0.
        dow_ok = (moment.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


@dataclass(frozen=True)
class OverlapWindow:
    """A run of consecutive minutes on which both schedules fire.

    ``end`` is exclusive: one minute after the last shared firing.
    """

    start: datetime
    end: datetime
    firings: int


@dataclass(frozen=True)
class CronWindowReport:
    """Firing counts and shared firing windows of two schedules."""

    start: datetime
    end: datetime
    first_count: int
    second_count: int
    overlap_count: int
    windows: tuple[OverlapWindow, ...]


def _parse_number(text: str, name: str, low: int, high: int) -> int:
    if not text.isascii() or not text.isdigit():
        raise ValueError(f"invalid {name} value {text!r}")
    value = int(text)
    if not low <= value <= high:
        raise ValueError(f"{name} value {value} outside {low}-{high}")
    return value


def _parse_field(text: str, name: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for part in text.split(","):
        if not part:
            raise ValueError(f"empty list item in {name} field {text!r}")
        base, slash, step_text = part.partition("/")
        step = 1
        if slash:
            step = _parse_number(step_text, f"{name} step", 1, high - low + 1)
        if base == "*":
            first, last = low, high
        elif "-" in base:
            first_text, _, last_text = base.partition("-")
            first = _parse_number(first_text, name, low, high)
            last = _parse_number(last_text, name, low, high)
            if first > last:
                raise ValueError(f"reversed {name} range {base!r}")
        else:
            first = _parse_number(base, name, low, high)
            last = high if slash else first
        values.update(range(first, last + 1, step))
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression; raise ``ValueError`` if malformed."""
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be a str, got {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != len(_FIELDS):
        raise ValueError(
            f"cron expression must have {len(_FIELDS)} fields, got {len(fields)}: {expression!r}"
        )
    minutes, hours, days_of_month, months, days_of_week = (
        _parse_field(text, name, low, high) for text, (name, low, high) in zip(fields, _FIELDS)
    )
    if 7 in days_of_week:
        days_of_week = (days_of_week - {7}) | {0}
    return CronSchedule(
        expression=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=days_of_week,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _check_interval(start: datetime, end: datetime) -> None:
    for label, value in (("start", start), ("end", end)):
        if not isinstance(value, datetime):
            raise TypeError(f"{label} must be a datetime, got {type(value).__name__}")
        if value.utcoffset() != timedelta(0):
            raise ValueError(f"{label} must be a timezone-aware UTC datetime")
    if end < start:
        raise ValueError("end must not be before start")
    if end - start > MAX_SPAN:
        raise ValueError(f"interval longer than {MAX_SPAN.days} days")


def _iter_firings(schedule: CronSchedule, start: datetime, end: datetime) -> Iterator[datetime]:
    if start == end:
        return
    hours = sorted(schedule.hours)
    minutes = sorted(schedule.minutes)
    day = datetime.combine(start.date(), time(), tzinfo=timezone.utc)
    while day < end:
        if schedule.matches_day(day):
            for hour in hours:
                for minute in minutes:
                    moment = day.replace(hour=hour, minute=minute)
                    if start <= moment < end:
                        yield moment
        day += timedelta(days=1)


def firing_times(schedule: CronSchedule, start: datetime, end: datetime) -> tuple[datetime, ...]:
    """Return every firing of ``schedule`` in ``[start, end)``, in order."""
    if not isinstance(schedule, CronSchedule):
        raise TypeError(f"schedule must be a CronSchedule, got {type(schedule).__name__}")
    _check_interval(start, end)
    utc_start = start.astimezone(timezone.utc)
    utc_end = end.astimezone(timezone.utc)
    return tuple(_iter_firings(schedule, utc_start, utc_end))


def _merge_windows(moments: list[datetime]) -> tuple[OverlapWindow, ...]:
    windows: list[OverlapWindow] = []
    for moment in moments:
        if windows and windows[-1].end == moment:
            last = windows[-1]
            windows[-1] = OverlapWindow(last.start, moment + _MINUTE, last.firings + 1)
        else:
            windows.append(OverlapWindow(moment, moment + _MINUTE, 1))
    return tuple(windows)


def compare_cron_window(
    first: str | CronSchedule,
    second: str | CronSchedule,
    start: datetime,
    end: datetime,
) -> CronWindowReport:
    """Count firings of two schedules in ``[start, end)`` and their overlap."""
    schedules = [s if isinstance(s, CronSchedule) else parse_cron(s) for s in (first, second)]
    first_times = firing_times(schedules[0], start, end)
    second_times = firing_times(schedules[1], start, end)
    shared = sorted(set(first_times).intersection(second_times))
    return CronWindowReport(
        start=start,
        end=end,
        first_count=len(first_times),
        second_count=len(second_times),
        overlap_count=len(shared),
        windows=_merge_windows(shared),
    )
