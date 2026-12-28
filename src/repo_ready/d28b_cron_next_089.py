"""Deterministic next-fire computation for standard 5-field cron expressions.

Variant d28b-089. Stdlib only.

Expression format: ``minute hour day-of-month month day-of-week``, fields
separated by single ASCII spaces. Each field is a comma-separated list of
items; an item is ``*``, ``N``, ``N-M``, optionally followed by ``/S``
(step). ``*/S`` and ``N/S`` are accepted. Month and day-of-week also accept
three-letter English names (case-insensitive). Day-of-week accepts 0-7
where both 0 and 7 mean Sunday.

Day-of-month and day-of-week follow the classic cron rule: when both fields
are restricted (do not start with ``*``) a day matches if either matches;
otherwise both must match.

All times are UTC. Naive datetimes are rejected; aware datetimes are
converted to UTC. Returned datetimes are timezone-aware UTC with seconds and
microseconds set to zero.

Errors:
- ``TypeError`` for arguments of the wrong type.
- ``ValueError`` for malformed expressions, out-of-range values, naive
  datetimes, and when no fire time exists within the search horizon.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronSchedule",
    "MAX_EXPRESSION_LENGTH",
    "MAX_FIRE_TIMES",
    "SEARCH_HORIZON_YEARS",
    "cron_fire_times",
    "cron_next",
    "parse_cron",
]

MAX_EXPRESSION_LENGTH = 256
MAX_FIRE_TIMES = 1000
# Day-of-month x month x weekday combinations repeat on a 400-year cycle.
SEARCH_HORIZON_YEARS = 400

_MONTH_NAMES = {
    name: i
    for i, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}
_DOW_NAMES = {
    name: i for i, name in enumerate(("sun", "mon", "tue", "wed", "thu", "fri", "sat"))
}

_ITEM_RE = re.compile(
    r"(\*|[0-9]{1,4}|[A-Za-z]{3})(?:-([0-9]{1,4}|[A-Za-z]{3}))?(?:/([0-9]{1,4}))?"
)


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int] | None = None


_MINUTE = _FieldSpec("minute", 0, 59)
_HOUR = _FieldSpec("hour", 0, 23)
_DOM = _FieldSpec("day-of-month", 1, 31)
_MONTH = _FieldSpec("month", 1, 12, _MONTH_NAMES)
_DOW = _FieldSpec("day-of-week", 0, 7, _DOW_NAMES)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression: the allowed value set for each field."""

    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: datetime) -> bool:
        """Return True if the calendar date of ``day`` satisfies the day fields."""
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


def _parse_value(token: str, spec: _FieldSpec) -> int:
    if token.isdigit():
        value = int(token)
    else:
        if spec.names is None or token.lower() not in spec.names:
            raise ValueError(f"invalid {spec.name} value: {token!r}")
        value = spec.names[token.lower()]
    if not spec.low <= value <= spec.high:
        raise ValueError(
            f"{spec.name} value {token!r} out of range {spec.low}-{spec.high}"
        )
    return value


def _parse_field(text: str, spec: _FieldSpec) -> frozenset[int]:
    if not text:
        raise ValueError(f"empty {spec.name} field")
    values: set[int] = set()
    for item in text.split(","):
        match = _ITEM_RE.fullmatch(item)
        if match is None:
            raise ValueError(f"invalid {spec.name} item: {item!r}")
        start_tok, end_tok, step_tok = match.groups()

        step = 1
        if step_tok is not None:
            step = int(step_tok)
            if step < 1 or step > spec.high:
                raise ValueError(f"invalid {spec.name} step: {step_tok!r}")

        if start_tok == "*":
            if end_tok is not None:
                raise ValueError(f"invalid {spec.name} item: {item!r}")
            low, high = spec.low, spec.high
        else:
            low = _parse_value(start_tok, spec)
            if end_tok is not None:
                high = _parse_value(end_tok, spec)
                if high < low:
                    raise ValueError(f"{spec.name} range is reversed: {item!r}")
            elif step_tok is not None:
                high = spec.high
            else:
                high = low

        values.update(range(low, high + 1, step))

    if spec is _DOW and 7 in values:
        values.discard(7)
        values.add(0)
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression into a :class:`CronSchedule`.

    Raises TypeError if ``expression`` is not a str, ValueError if it is
    malformed.
    """
    if type(expression) is not str:
        raise TypeError(f"expression must be str, not {type(expression).__name__}")
    if not expression:
        raise ValueError("cron expression must not be empty")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"cron expression longer than {MAX_EXPRESSION_LENGTH} characters")

    fields = expression.split(" ")
    if len(fields) != 5:
        raise ValueError(f"cron expression must have 5 fields, got {len(fields)}")
    minute_t, hour_t, dom_t, month_t, dow_t = fields

    return CronSchedule(
        minutes=_parse_field(minute_t, _MINUTE),
        hours=_parse_field(hour_t, _HOUR),
        days_of_month=_parse_field(dom_t, _DOM),
        months=_parse_field(month_t, _MONTH),
        days_of_week=_parse_field(dow_t, _DOW),
        dom_restricted=not dom_t.startswith("*"),
        dow_restricted=not dow_t.startswith("*"),
    )


def _check_after(after: object) -> datetime:
    if not isinstance(after, datetime):
        raise TypeError(f"after must be datetime, not {type(after).__name__}")
    if after.tzinfo is None or after.utcoffset() is None:
        raise ValueError("after must be a timezone-aware datetime")
    return after.astimezone(timezone.utc).replace(second=0, microsecond=0)


def _as_schedule(expression: object) -> CronSchedule:
    if isinstance(expression, CronSchedule):
        return expression
    return parse_cron(expression)  # type: ignore[arg-type]


def _next_fire(schedule: CronSchedule, after_naive: datetime) -> datetime:
    """Return the first matching minute strictly after ``after_naive`` (naive UTC)."""
    limit_year = after_naive.year + SEARCH_HORIZON_YEARS
    t = after_naive + timedelta(minutes=1)
    while t.year <= limit_year:
        if t.month not in schedule.months:
            year, month = (t.year + 1, 1) if t.month == 12 else (t.year, t.month + 1)
            t = datetime(year, month, 1)
            continue
        if not schedule.matches_day(t):
            t = datetime(t.year, t.month, t.day) + timedelta(days=1)
            continue
        if t.hour not in schedule.hours:
            t = t.replace(minute=0) + timedelta(hours=1)
            continue
        if t.minute not in schedule.minutes:
            t = t + timedelta(minutes=1)
            continue
        return t
    raise ValueError("no matching fire time within the search horizon")


def cron_next(expression: str | CronSchedule, after: datetime) -> datetime:
    """Return the first UTC fire time strictly after ``after``.

    ``expression`` is a cron string or an already-parsed CronSchedule.
    Raises TypeError for wrong argument types, ValueError for malformed
    expressions, naive datetimes, or when no fire time is representable.
    """
    schedule = _as_schedule(expression)
    after_utc = _check_after(after)
    naive = after_utc.replace(tzinfo=None)
    try:
        found = _next_fire(schedule, naive)
    except OverflowError as exc:
        raise ValueError("no fire time representable after the given datetime") from exc
    return found.replace(tzinfo=timezone.utc)


def cron_fire_times(
    expression: str | CronSchedule, after: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` fire times after ``after``, strictly increasing.

    ``count`` must be an int (not bool) in 0..MAX_FIRE_TIMES.
    """
    if type(count) is not int:
        raise TypeError(f"count must be int, not {type(count).__name__}")
    if not 0 <= count <= MAX_FIRE_TIMES:
        raise ValueError(f"count must be in 0..{MAX_FIRE_TIMES}, got {count}")
    schedule = _as_schedule(expression)
    current = _check_after(after)
    results: list[datetime] = []
    for _ in range(count):
        try:
            found = _next_fire(schedule, current.replace(tzinfo=None))
        except OverflowError as exc:
            raise ValueError("no fire time representable after the given datetime") from exc
        current = found.replace(tzinfo=timezone.utc)
        results.append(current)
    return results
