"""Firing counts and overlap windows for two 5-field cron schedules (d28d-157).

A schedule is written as the usual five whitespace-separated fields::

    minute hour day-of-month month day-of-week

Each field accepts ``*``, a number, a range ``a-b``, a step ``*/n`` or
``a-b/n``, and comma-separated lists of these.  Day-of-week accepts 0-7 where
both 0 and 7 mean Sunday.  Names (``MON``, ``JAN``) are not supported.

Day matching follows the classic cron rule: when both day-of-month and
day-of-week are restricted (do not start with ``*``), a day matches if either
field matches; otherwise both fields must match.

Every time is interpreted in UTC.  Intervals are half-open ``[start, end)``
and have minute resolution: a firing at ``HH:MM:00`` belongs to the interval
when ``start <= HH:MM:00 < end``.  Only timezone-aware datetimes with a zero
UTC offset are accepted.  Intervals may span at most :data:`MAX_SPAN_DAYS`.

Only the standard library is used.  All results are deterministic and sorted
in ascending time order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

__all__ = [
    "MAX_SPAN_DAYS",
    "CronSchedule",
    "OverlapWindow",
    "count_firings",
    "count_overlap_minutes",
    "firing_times",
    "overlap_windows",
    "parse_cron",
]

MAX_SPAN_DAYS = 366
"""Largest allowed interval length, in days."""

_FIELD_BOUNDS: tuple[tuple[str, int, int], ...] = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day-of-month", 1, 31),
    ("month", 1, 12),
    ("day-of-week", 0, 7),
)
_FIELD_COUNT = len(_FIELD_BOUNDS)
_NUMBER_RE = re.compile(r"[0-9]+")
_ONE_MINUTE = timedelta(minutes=1)


def _parse_number(token: str, low: int, high: int, name: str) -> int:
    if not _NUMBER_RE.fullmatch(token):
        raise ValueError(f"{name}: expected a number, got {token!r}")
    value = int(token)
    if not low <= value <= high:
        raise ValueError(f"{name}: value {value} outside {low}-{high}")
    return value


def _parse_field(text: str, low: int, high: int, name: str) -> frozenset[int]:
    """Expand one cron field into the set of values it selects."""
    if text == "":
        raise ValueError(f"{name}: empty field")
    values: set[int] = set()
    for part in text.split(","):
        if part == "":
            raise ValueError(f"{name}: empty list item in {text!r}")
        base, slash, step_text = part.partition("/")
        if slash:
            step = _parse_number(step_text, 1, high - low + 1, f"{name} step")
        else:
            step = 1
        if base == "*":
            start, stop = low, high
        elif "-" in base:
            first, dash, last = base.partition("-")
            if not dash or "-" in last:
                raise ValueError(f"{name}: malformed range {base!r}")
            start = _parse_number(first, low, high, name)
            stop = _parse_number(last, low, high, name)
            if start > stop:
                raise ValueError(f"{name}: range {base!r} runs backwards")
        else:
            start = _parse_number(base, low, high, name)
            # "n/step" means n through the top of the field, stepping by step.
            stop = high if slash else start
        values.update(range(start, stop + 1, step))
    if name == "day-of-week":
        # 7 is an alias for Sunday (0).
        values = {0 if v == 7 else v for v in values}
    return frozenset(values)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed 5-field cron schedule.

    Construct with :func:`parse_cron`, or directly; direct construction is
    validated the same way.
    """

    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool
    source: str

    def __post_init__(self) -> None:
        sets = (
            ("minutes", self.minutes, 0, 59),
            ("hours", self.hours, 0, 23),
            ("days_of_month", self.days_of_month, 1, 31),
            ("months", self.months, 1, 12),
            ("days_of_week", self.days_of_week, 0, 6),
        )
        for name, value, low, high in sets:
            if not isinstance(value, frozenset) or not value:
                raise TypeError(f"{name} must be a non-empty frozenset of int")
            for item in value:
                if type(item) is not int:
                    raise TypeError(f"{name} must hold only int values, got {item!r}")
                if not low <= item <= high:
                    raise ValueError(f"{name}: invalid value {item!r}")
        for name, flag in (("dom_restricted", self.dom_restricted),
                           ("dow_restricted", self.dow_restricted)):
            if type(flag) is not bool:
                raise TypeError(f"{name} must be a bool")
        if not isinstance(self.source, str):
            raise TypeError("source must be a str")

    def matches(self, moment: datetime) -> bool:
        """Return True if the schedule fires at the minute of ``moment`` (UTC)."""
        if moment.minute not in self.minutes or moment.hour not in self.hours:
            return False
        if moment.month not in self.months:
            return False
        return self._day_matches(moment.day, moment.isoweekday() % 7)

    def _day_matches(self, day_of_month: int, weekday: int) -> bool:
        dom_ok = day_of_month in self.days_of_month
        dow_ok = weekday in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression.

    Raises:
        TypeError: if ``expression`` is not a ``str``.
        ValueError: if the expression is empty, does not have exactly five
            fields, or any field is malformed or out of range.
    """
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be a str, not {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != _FIELD_COUNT:
        raise ValueError(
            f"cron expression needs {_FIELD_COUNT} fields, got {len(fields)}: {expression!r}"
        )
    parsed = [
        _parse_field(text, low, high, name)
        for text, (name, low, high) in zip(fields, _FIELD_BOUNDS)
    ]
    dow = parsed[4]
    return CronSchedule(
        minutes=parsed[0],
        hours=parsed[1],
        days_of_month=parsed[2],
        months=parsed[3],
        days_of_week=frozenset(dow),
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
        source=" ".join(fields),
    )


@dataclass(frozen=True)
class OverlapWindow:
    """A maximal run of consecutive minutes in which both schedules fire.

    ``start`` is the first firing minute and ``end`` is exclusive, so the
    window covers ``(end - start)`` minutes.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        _check_utc_datetime(self.start, "start")
        _check_utc_datetime(self.end, "end")
        if self.end <= self.start:
            raise ValueError("overlap window end must be after start")

    @property
    def minutes(self) -> int:
        """Number of minutes the window covers."""
        return int((self.end - self.start) // _ONE_MINUTE)


def _check_utc_datetime(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None or offset != timedelta(0):
        raise ValueError(f"{name} must be a timezone-aware UTC datetime")
    return value


def _coerce_schedule(schedule: object, name: str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    if isinstance(schedule, str):
        return parse_cron(schedule)
    raise TypeError(f"{name} must be a CronSchedule or cron str, not {type(schedule).__name__}")


def _normalise_interval(start: object, end: object) -> tuple[datetime, datetime]:
    """Validate ``[start, end)`` and return it as naive UTC minute bounds.

    ``start`` is rounded up to the next whole minute so that every returned
    minute ``m`` satisfies ``start <= m < end``.
    """
    _check_utc_datetime(start, "start")
    _check_utc_datetime(end, "end")
    if end < start:  # both are aware UTC, so this comparison is safe
        raise ValueError("end must not be before start")
    if end - start > timedelta(days=MAX_SPAN_DAYS):  # checked before any rounding
        raise ValueError(f"interval longer than {MAX_SPAN_DAYS} days")
    try:
        lo = start.replace(tzinfo=None)
        if lo.second or lo.microsecond:
            lo = lo.replace(second=0, microsecond=0) + _ONE_MINUTE
        hi = end.replace(tzinfo=None)
        if hi.second or hi.microsecond:
            # Only whole minutes can fire; a partial minute before end is
            # excluded because its :00 mark is at or after end.
            floor = hi.replace(second=0, microsecond=0)
            hi = floor if floor == hi else floor + _ONE_MINUTE
    except OverflowError as exc:
        raise ValueError("interval end is too close to the maximum datetime") from exc
    return lo, hi


def _iter_minutes(schedule: CronSchedule, lo: datetime, hi: datetime) -> list[datetime]:
    """Naive UTC minutes in ``[lo, hi)`` at which ``schedule`` fires, ascending."""
    result: list[datetime] = []
    if hi <= lo:
        return result
    day = lo.replace(hour=0, minute=0)
    while day < hi:
        if (
            day.month in schedule.months
            and schedule._day_matches(day.day, day.isoweekday() % 7)
        ):
            for hour in sorted(schedule.hours):
                hour_start = day.replace(hour=hour)
                if hour_start >= hi or hour_start.replace(minute=59) < lo:
                    continue
                for minute in sorted(schedule.minutes):
                    moment = hour_start.replace(minute=minute)
                    if lo <= moment < hi:
                        result.append(moment)
        if day.date() == date.max:
            break
        day += timedelta(days=1)
    return result


def firing_times(schedule: CronSchedule | str, start: datetime, end: datetime) -> list[datetime]:
    """Return every UTC firing minute of ``schedule`` in ``[start, end)``, ascending.

    Returned datetimes are timezone-aware UTC.

    Raises:
        TypeError: for a wrong argument type.
        ValueError: for a malformed expression, a non-UTC or naive datetime,
            ``end`` before ``start``, or an interval longer than
            :data:`MAX_SPAN_DAYS` days.
    """
    sched = _coerce_schedule(schedule, "schedule")
    lo, hi = _normalise_interval(start, end)
    return [m.replace(tzinfo=timezone.utc) for m in _iter_minutes(sched, lo, hi)]


def count_firings(schedule: CronSchedule | str, start: datetime, end: datetime) -> int:
    """Return how many times ``schedule`` fires in ``[start, end)``.

    Raises the same errors as :func:`firing_times`.
    """
    return len(firing_times(schedule, start, end))


def _minute_runs(minutes: list[datetime]) -> list[tuple[datetime, datetime]]:
    runs: list[tuple[datetime, datetime]] = []
    for moment in minutes:
        if runs and runs[-1][1] == moment:
            runs[-1] = (runs[-1][0], moment + _ONE_MINUTE)
        else:
            runs.append((moment, moment + _ONE_MINUTE))
    return runs


def _overlap_minutes(
    first: object, second: object, start: object, end: object
) -> list[datetime]:
    a = _coerce_schedule(first, "first")
    b = _coerce_schedule(second, "second")
    lo, hi = _normalise_interval(start, end)
    both = set(_iter_minutes(a, lo, hi)) & set(_iter_minutes(b, lo, hi))
    return sorted(both)


def overlap_windows(
    first: CronSchedule | str,
    second: CronSchedule | str,
    start: datetime,
    end: datetime,
) -> list[OverlapWindow]:
    """Return maximal runs of consecutive minutes in ``[start, end)`` where both fire.

    Windows are ascending and never touch: adjacent coinciding minutes are
    merged into one window.  Returns an empty list when the schedules never
    coincide.  Raises the same errors as :func:`firing_times`.
    """
    minutes = _overlap_minutes(first, second, start, end)
    return [
        OverlapWindow(
            start=run_start.replace(tzinfo=timezone.utc),
            end=run_end.replace(tzinfo=timezone.utc),
        )
        for run_start, run_end in _minute_runs(minutes)
    ]


def count_overlap_minutes(
    first: CronSchedule | str,
    second: CronSchedule | str,
    start: datetime,
    end: datetime,
) -> int:
    """Return the number of minutes in ``[start, end)`` where both schedules fire.

    Raises the same errors as :func:`firing_times`.
    """
    return len(_overlap_minutes(first, second, start, end))
