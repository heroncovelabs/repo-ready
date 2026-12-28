"""Evaluate standard 5-field cron expressions (variant d28b-049).

Fields are ``minute hour day-of-month month day-of-week``. Each field accepts
``*``, single values, ``a-b`` ranges, ``/step`` suffixes and comma-separated
lists. Month and day-of-week fields also accept three-letter English names
(``JAN``..``DEC``, ``SUN``..``SAT``); day-of-week ``7`` is an alias for Sunday.

As in classic cron, when both day-of-month and day-of-week are restricted
(neither starts with ``*``) a day matches if *either* field matches.

All computations are done in UTC and are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronError",
    "CronField",
    "CronSchedule",
    "next_fire",
    "next_fires",
    "parse_cron",
]

MAX_SEARCH_YEARS = 10
"""Upper bound on how far ahead the search runs (covers the 8-year leap gap)."""

_NUMBER = re.compile(r"[0-9]+")
_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_DOW_NAMES = {
    name: index for index, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}
# Longest possible length of each month, so 29 February is reachable.
_MAX_MONTH_DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


class CronError(ValueError):
    """Raised for malformed cron expressions or invalid arguments."""


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_SPECS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day-of-month", 1, 31, {}),
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    # 7 is accepted as Sunday and folded to 0 after parsing.
    _FieldSpec("day-of-week", 0, 7, _DOW_NAMES),
)


@dataclass(frozen=True)
class CronField:
    """A parsed cron field: its sorted allowed values and whether it was ``*``-based."""

    values: tuple[int, ...]
    wildcard: bool

    def __contains__(self, value: object) -> bool:
        return value in self.values


@dataclass(frozen=True)
class CronSchedule:
    """A validated cron schedule."""

    expression: str
    minute: CronField
    hour: CronField
    day_of_month: CronField
    month: CronField
    day_of_week: CronField

    def matches_day(self, moment: datetime) -> bool:
        """Return whether the calendar day of ``moment`` satisfies the day fields."""
        dom_match = moment.day in self.day_of_month
        # Python weekday: Monday=0; cron: Sunday=0.
        dow_match = (moment.weekday() + 1) % 7 in self.day_of_week
        if self.day_of_month.wildcard or self.day_of_week.wildcard:
            return dom_match and dow_match
        return dom_match or dow_match

    def matches(self, moment: datetime) -> bool:
        """Return whether ``moment`` (minute precision) is a fire time."""
        return (
            moment.minute in self.minute
            and moment.hour in self.hour
            and moment.month in self.month
            and self.matches_day(moment)
        )


def _parse_value(token: str, spec: _FieldSpec) -> int:
    upper = token.upper()
    if upper in spec.names:
        return spec.names[upper]
    if not _NUMBER.fullmatch(token):
        raise CronError(f"invalid {spec.name} value {token!r}")
    value = int(token)
    if not spec.low <= value <= spec.high:
        raise CronError(f"{spec.name} value {value} out of range {spec.low}-{spec.high}")
    return value


def _parse_item(item: str, spec: _FieldSpec) -> set[int]:
    base, sep, step_text = item.partition("/")
    step = 1
    if sep:
        if not _NUMBER.fullmatch(step_text):
            raise CronError(f"invalid {spec.name} step {step_text!r}")
        step = int(step_text)
        if step < 1:
            raise CronError(f"{spec.name} step must be at least 1")

    if base == "*":
        start, end = spec.low, spec.high
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        start = _parse_value(start_text, spec)
        end = _parse_value(end_text, spec)
        if start > end:
            raise CronError(f"{spec.name} range {base!r} is reversed")
    else:
        start = _parse_value(base, spec)
        # "n/step" means "from n to the field maximum every step".
        end = spec.high if sep else start
    return set(range(start, end + 1, step))


def _parse_field(text: str, spec: _FieldSpec) -> CronField:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronError(f"empty list item in {spec.name} field {text!r}")
        values |= _parse_item(item, spec)
    if spec.name == "day-of-week" and 7 in values:
        values.discard(7)
        values.add(0)
    return CronField(values=tuple(sorted(values)), wildcard=text.startswith("*"))


def parse_cron(expression: str) -> CronSchedule:
    """Parse and validate a 5-field cron expression."""
    if not isinstance(expression, str):
        raise CronError(f"cron expression must be a str, got {type(expression).__name__}")
    parts = expression.split()
    if not parts:
        raise CronError("cron expression is empty")
    if len(parts) != len(_SPECS):
        raise CronError(f"cron expression must have 5 fields, got {len(parts)}")

    minute, hour, dom, month, dow = (
        _parse_field(text, spec) for text, spec in zip(parts, _SPECS)
    )
    schedule = CronSchedule(" ".join(parts), minute, hour, dom, month, dow)

    # Without a day-of-week alternative, the day-of-month must fit some month.
    if dow.wildcard and not any(
        dom.values[0] <= _MAX_MONTH_DAYS[m - 1] for m in month.values
    ):
        raise CronError(f"cron expression {schedule.expression!r} can never fire")
    return schedule


def _coerce(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def _to_utc(after: datetime) -> datetime:
    if not isinstance(after, datetime):
        raise CronError(f"after must be a datetime, got {type(after).__name__}")
    if after.tzinfo is None or after.utcoffset() is None:
        raise CronError("after must be timezone-aware")
    return after.astimezone(timezone.utc)


def _next_month_start(moment: datetime) -> datetime:
    if moment.month == 12:
        return moment.replace(year=moment.year + 1, month=1, day=1, hour=0, minute=0)
    return moment.replace(month=moment.month + 1, day=1, hour=0, minute=0)


def _search(schedule: CronSchedule, after: datetime) -> datetime:
    """Return the first fire time strictly after the UTC datetime ``after``."""
    limit_year = after.year + MAX_SEARCH_YEARS
    try:
        moment = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
        while moment.year <= limit_year:
            if moment.month not in schedule.month:
                moment = _next_month_start(moment)
            elif not schedule.matches_day(moment):
                moment = moment.replace(hour=0, minute=0) + timedelta(days=1)
            elif moment.hour not in schedule.hour:
                moment = moment.replace(minute=0) + timedelta(hours=1)
            elif moment.minute not in schedule.minute:
                moment += timedelta(minutes=1)
            else:
                return moment
    except (OverflowError, ValueError):
        # Stepping past datetime.max (year 9999) means there is no next fire.
        pass
    raise CronError(
        f"no fire time for {schedule.expression!r} after {after.isoformat()} "
        f"within {MAX_SEARCH_YEARS} years"
    )


def next_fire(schedule: CronSchedule | str, after: datetime) -> datetime:
    """Return the first fire time strictly after ``after``, as an aware UTC datetime."""
    return _search(_coerce(schedule), _to_utc(after))


def next_fires(schedule: CronSchedule | str, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` fire times after ``after`` in ascending order."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise CronError(f"count must be an int, got {type(count).__name__}")
    if count < 0:
        raise CronError("count must be non-negative")
    parsed = _coerce(schedule)
    moment = _to_utc(after)
    fires: list[datetime] = []
    for _ in range(count):
        moment = _search(parsed, moment)
        fires.append(moment)
    return fires
