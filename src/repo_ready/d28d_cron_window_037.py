"""Firing counts and overlap windows for two 5-field cron schedules.

Pure standard library.  Schedules use the classic cron layout
``minute hour day-of-month month day-of-week`` with these tokens per field:

- ``*`` (all values), ``N`` (single value), ``A-B`` (range),
  ``*/S`` or ``A-B/S`` (step), and comma-separated lists of those.

Day-of-week accepts 0-7 (0 and 7 are Sunday).  When both day-of-month and
day-of-week are restricted (neither is ``*``), a minute fires when either
matches, as in standard cron.

:func:`compute_cron_window` evaluates two schedules over a bounded UTC
interval ``[start, end)`` at one-minute resolution and returns a
:class:`CronWindowResult` with the firing counts of each schedule, the number
of minutes both fire, and the overlap windows as contiguous ``(start, end)``
intervals in chronological order.  Intervals are half-open; ``end`` is the
first minute that is no longer covered.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronSchedule",
    "CronWindowResult",
    "MAX_WINDOW_MINUTES",
    "compute_cron_window",
    "parse_cron",
]

#: Upper bound on the evaluated interval (366 days) to keep work bounded.
MAX_WINDOW_MINUTES = 366 * 24 * 60

_FIELD_RANGES = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day-of-month", 1, 31),
    ("month", 1, 12),
    ("day-of-week", 0, 7),
)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed 5-field cron schedule; each field is a frozenset of values."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches(self, moment: datetime) -> bool:
        """Return True when this schedule fires at the minute of ``moment``."""
        if moment.minute not in self.minutes or moment.hour not in self.hours:
            return False
        if moment.month not in self.months:
            return False
        dom_ok = moment.day in self.days_of_month
        # Python: Monday=0 .. Sunday=6; cron: Sunday=0 .. Saturday=6.
        cron_dow = (moment.weekday() + 1) % 7
        dow_ok = cron_dow in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        if self.dom_restricted:
            return dom_ok
        if self.dow_restricted:
            return dow_ok
        return True


@dataclass(frozen=True)
class CronWindowResult:
    """Outcome of comparing two schedules over ``[start, end)`` in UTC."""

    start: datetime
    end: datetime
    minutes_evaluated: int
    firings_a: int
    firings_b: int
    overlap_minutes: int
    overlap_windows: tuple[tuple[datetime, datetime], ...]


def _parse_value(token: str, name: str, low: int, high: int) -> int:
    if not token.isdigit():
        raise ValueError(f"{name}: invalid value {token!r}")
    value = int(token)
    if not low <= value <= high:
        raise ValueError(f"{name}: value {value} outside {low}-{high}")
    return value


def _parse_part(part: str, name: str, low: int, high: int) -> set[int]:
    if not part:
        raise ValueError(f"{name}: empty list element")
    step = 1
    base = part
    if "/" in part:
        base, _, step_text = part.partition("/")
        if not step_text.isdigit() or int(step_text) == 0:
            raise ValueError(f"{name}: invalid step {step_text!r}")
        step = int(step_text)
    if base == "*":
        first, last = low, high
    elif "-" in base:
        left, _, right = base.partition("-")
        first = _parse_value(left, name, low, high)
        last = _parse_value(right, name, low, high)
        if first > last:
            raise ValueError(f"{name}: range {base!r} is descending")
    else:
        if "/" in part:
            raise ValueError(f"{name}: step requires '*' or a range: {part!r}")
        value = _parse_value(base, name, low, high)
        return {value}
    return set(range(first, last + 1, step))


def _parse_field(text: str, name: str, low: int, high: int) -> tuple[frozenset[int], bool]:
    if not text:
        raise ValueError(f"{name}: field is empty")
    parts = text.split(",")
    values: set[int] = set()
    for part in parts:
        if part == "*" and len(parts) > 1:
            raise ValueError(f"{name}: '*' cannot be combined with other values")
        values |= _parse_part(part, name, low, high)
    return frozenset(values), text.strip() != "*"


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression, raising :class:`ValueError` if malformed."""
    if not isinstance(expression, str):
        raise ValueError(f"cron expression must be a string, got {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError(f"cron expression needs 5 fields, got {len(fields)}: {expression!r}")
    parsed = [
        _parse_field(text, name, low, high)
        for text, (name, low, high) in zip(fields, _FIELD_RANGES)
    ]
    dow_values = {0 if value == 7 else value for value in parsed[4][0]}
    return CronSchedule(
        expression=" ".join(fields),
        minutes=parsed[0][0],
        hours=parsed[1][0],
        days_of_month=parsed[2][0],
        months=parsed[3][0],
        days_of_week=frozenset(dow_values),
        dom_restricted=parsed[2][1],
        dow_restricted=parsed[4][1],
    )


def _check_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be a UTC-aware datetime")
    return value.astimezone(timezone.utc).replace(second=0, microsecond=0)


def compute_cron_window(
    schedule_a: str,
    schedule_b: str,
    *,
    start: datetime,
    end: datetime,
) -> CronWindowResult:
    """Compare two cron schedules over the UTC interval ``[start, end)``.

    Times are evaluated at minute resolution; seconds and microseconds are
    truncated.  Raises :class:`ValueError` for malformed schedules, non-UTC or
    naive datetimes, an empty or reversed interval, or an interval longer than
    :data:`MAX_WINDOW_MINUTES`.
    """
    sched_a = parse_cron(schedule_a)
    sched_b = parse_cron(schedule_b)
    start_utc = _check_utc(start, "start")
    end_utc = _check_utc(end, "end")
    if end_utc <= start_utc:
        raise ValueError("end must be after start")
    total = int((end_utc - start_utc) // timedelta(minutes=1))
    if total > MAX_WINDOW_MINUTES:
        raise ValueError(f"interval exceeds {MAX_WINDOW_MINUTES} minutes")

    firings_a = 0
    firings_b = 0
    overlap_minutes = 0
    windows: list[tuple[datetime, datetime]] = []
    open_start: datetime | None = None
    cursor = start_utc
    for _ in range(total):
        fires_a = sched_a.matches(cursor)
        fires_b = sched_b.matches(cursor)
        firings_a += fires_a
        firings_b += fires_b
        if fires_a and fires_b:
            overlap_minutes += 1
            if open_start is None:
                open_start = cursor
        elif open_start is not None:
            windows.append((open_start, cursor))
            open_start = None
        cursor += timedelta(minutes=1)
    if open_start is not None:
        windows.append((open_start, cursor))

    return CronWindowResult(
        start=start_utc,
        end=end_utc,
        minutes_evaluated=total,
        firings_a=firings_a,
        firings_b=firings_b,
        overlap_minutes=overlap_minutes,
        overlap_windows=tuple(windows),
    )
