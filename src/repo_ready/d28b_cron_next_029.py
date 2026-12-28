"""Evaluate standard 5-field cron expressions (variant d28b-029).

Supports the classic ``minute hour day-of-month month day-of-week`` syntax:
``*``, single values, ranges (``a-b``), steps (``*/n``, ``a-b/n``, ``a/n``),
comma-separated lists, and three-letter month / weekday names. Day-of-week
accepts ``0``-``7`` where both ``0`` and ``7`` mean Sunday.

When both day-of-month and day-of-week are restricted (neither starts with
``*``), a day matches if *either* field matches, following Vixie cron.

All computations are performed in UTC and are fully deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronError",
    "CronSchedule",
    "MAX_FIRES",
    "SEARCH_HORIZON_DAYS",
    "next_fire",
    "next_fires",
    "parse_cron",
]

MAX_FIRES = 10_000
# Eight years always contains a leap day (century years such as 2100 skip one).
SEARCH_HORIZON_DAYS = 366 * 8

_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}
_DOW_NAMES = {
    name: index
    for index, name in enumerate(("sun", "mon", "tue", "wed", "thu", "fri", "sat"))
}
_MAX_DAYS_IN_MONTH = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


class CronError(ValueError):
    """Raised for malformed cron expressions or unsatisfiable requests."""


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
    _FieldSpec("day-of-week", 0, 7, _DOW_NAMES),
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
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, moment: datetime) -> bool:
        """Return True if the calendar date of ``moment`` satisfies the schedule."""
        if moment.month not in self.months:
            return False
        dom_ok = moment.day in self.days_of_month
        # Python: Monday == 0; cron: Sunday == 0.
        dow_ok = (moment.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Return True if ``moment`` (to the minute) is a fire time."""
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment)
        )


def _parse_value(token: str, spec: _FieldSpec) -> int:
    lowered = token.lower()
    if lowered in spec.aliases:
        return spec.aliases[lowered]
    if not token.isascii() or not token.isdigit():
        raise CronError(f"invalid {spec.name} value: {token!r}")
    value = int(token)
    if not spec.low <= value <= spec.high:
        raise CronError(
            f"{spec.name} value {value} out of range {spec.low}-{spec.high}"
        )
    return value


def _parse_part(part: str, spec: _FieldSpec) -> set[int]:
    if not part:
        raise CronError(f"empty list element in {spec.name} field")
    range_part, slash, step_text = part.partition("/")
    step = 1
    if slash:
        if not step_text.isascii() or not step_text.isdigit() or int(step_text) == 0:
            raise CronError(f"invalid {spec.name} step: {step_text!r}")
        step = int(step_text)

    if range_part == "*":
        start, end = spec.low, spec.high
    elif "-" in range_part:
        start_text, _, end_text = range_part.partition("-")
        start = _parse_value(start_text, spec)
        end = _parse_value(end_text, spec)
        if start > end:
            raise CronError(f"{spec.name} range {range_part!r} is descending")
    else:
        start = _parse_value(range_part, spec)
        end = spec.high if slash else start
    return set(range(start, end + 1, step))


def _parse_field(text: str, spec: _FieldSpec) -> tuple[int, ...]:
    values: set[int] = set()
    for part in text.split(","):
        values |= _parse_part(part, spec)
    return tuple(sorted(values))


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression into a :class:`CronSchedule`.

    Raises :class:`CronError` on any malformed or unsatisfiable expression.
    """
    if not isinstance(expression, str):
        raise CronError("cron expression must be a string")
    fields = expression.split()
    if not fields:
        raise CronError("cron expression is empty")
    if len(fields) != len(_FIELDS):
        raise CronError(f"expected 5 fields, got {len(fields)}")

    minutes, hours, doms, months, dows = (
        _parse_field(text, spec) for text, spec in zip(fields, _FIELDS)
    )
    # Fold 7 (Sunday) onto 0.
    dows = tuple(sorted({value % 7 for value in dows}))
    schedule = CronSchedule(
        expression=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=dows,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )
    if not (schedule.dom_restricted and schedule.dow_restricted) and not any(
        doms[0] <= _MAX_DAYS_IN_MONTH[month - 1] for month in months
    ):
        raise CronError(f"expression {schedule.expression!r} can never fire")
    return schedule


def _as_schedule(cron: str | CronSchedule) -> CronSchedule:
    if isinstance(cron, CronSchedule):
        return cron
    return parse_cron(cron)


def _to_utc(after: datetime) -> datetime:
    if not isinstance(after, datetime):
        raise CronError("'after' must be a datetime")
    if after.tzinfo is None or after.utcoffset() is None:
        raise CronError("'after' must be timezone-aware")
    return after.astimezone(timezone.utc)


def _next_after(schedule: CronSchedule, after_utc: datetime) -> datetime:
    try:
        candidate = after_utc.replace(second=0, microsecond=0) + timedelta(minutes=1)
    except OverflowError:
        raise CronError("no fire time representable after the given datetime") from None
    day = candidate.replace(hour=0, minute=0)
    for offset in range(SEARCH_HORIZON_DAYS + 1):
        if offset:
            try:
                day += timedelta(days=1)
            except OverflowError:
                break
        if not schedule.matches_day(day):
            continue
        for hour in schedule.hours:
            for minute in schedule.minutes:
                moment = day.replace(hour=hour, minute=minute)
                if moment >= candidate:
                    return moment
    raise CronError(
        f"expression {schedule.expression!r} has no fire time within the search horizon"
    )


def next_fire(cron: str | CronSchedule, after: datetime) -> datetime:
    """Return the first UTC fire time strictly after ``after``.

    ``after`` must be timezone-aware; the result is UTC with zero seconds.
    """
    schedule = _as_schedule(cron)
    return _next_after(schedule, _to_utc(after))


def next_fires(cron: str | CronSchedule, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` UTC fire times strictly after ``after``, ascending."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise CronError("count must be an integer")
    if not 0 <= count <= MAX_FIRES:
        raise CronError(f"count must be between 0 and {MAX_FIRES}")
    schedule = _as_schedule(cron)
    current = _to_utc(after)
    fires: list[datetime] = []
    for _ in range(count):
        current = _next_after(schedule, current)
        fires.append(current)
    return fires
