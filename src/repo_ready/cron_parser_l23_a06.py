"""Strict 5-field cron parser with deterministic UTC fire-time iteration.

``parse_cron(expression)`` parses ``minute hour day-of-month month day-of-week``
(separated by whitespace) into a :class:`CronSchedule`.  Each field accepts
``*``, single values, ``a-b`` ranges, ``*/n``, ``a/n`` and ``a-b/n`` steps and
comma-separated lists of those.  Months accept ``jan``..``dec`` and weekdays
accept ``sun``..``sat`` (case-insensitive).  Day-of-week ``7`` is an alias
for Sunday.

Day matching follows the standard cron union rule: when both the
day-of-month and the day-of-week fields are restricted (do not start with
``*``), a day matches if either field matches; otherwise both must match.

``next_fire_times`` and ``fire_times_between`` iterate fire times in UTC.
Naive datetimes are taken to be UTC; aware datetimes must have a zero UTC
offset.  Every returned datetime is timezone-aware UTC.

Errors are raised as :class:`CronParseError` (a ``ValueError``) carrying the
expression, the offending field name (``None`` for expression-level errors)
and a short reason.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

__all__ = [
    "CronParseError",
    "CronSchedule",
    "ensure_utc",
    "fire_times_between",
    "next_fire_times",
    "parse_cron",
    "parse_field",
]

UTC = timezone.utc

FIELD_NAMES = ("minute", "hour", "day_of_month", "month", "day_of_week")

MONTH_NAMES = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
WEEKDAY_NAMES = {"sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6}

# field name -> (lowest, highest, named values or None)
_BOUNDS: dict[str, tuple[int, int, dict[str, int] | None]] = {
    "minute": (0, 59, None),
    "hour": (0, 23, None),
    "day_of_month": (1, 31, None),
    "month": (1, 12, MONTH_NAMES),
    "day_of_week": (0, 7, WEEKDAY_NAMES),
}

# Day-of-month and day-of-week are searched for at most this many days ahead.
# 400 years is one full Gregorian cycle, so every satisfiable schedule is found.
_SEARCH_DAYS = 400 * 366


class CronParseError(ValueError):
    """A malformed cron expression or field.

    Attributes:
        expression: the expression text that was rejected.
        field: the field name that failed, or ``None`` for expression-level
            errors such as a wrong number of fields.
        reason: a short human-readable reason.
    """

    def __init__(self, expression: str, field: str | None, reason: str) -> None:
        self.expression = expression
        self.field = field
        self.reason = reason
        if field is None:
            message = f"invalid cron expression {expression!r}: {reason}"
        else:
            message = f"invalid {field} field in cron expression {expression!r}: {reason}"
        super().__init__(message)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression.

    ``days_of_week`` holds values 0-6 (Sunday = 0); a ``7`` in the input is
    stored as ``0``.  ``dom_restricted`` / ``dow_restricted`` are ``False``
    when the corresponding field starts with ``*``.
    """

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool


def _parse_value(token: str, field: str, expression: str) -> int:
    """Parse one number or name token for ``field``, range-checked."""
    low, high, names = _BOUNDS[field]
    lowered = token.lower()
    if token.isdigit():
        value = int(token)
    elif names is not None and lowered in names:
        value = names[lowered]
    else:
        raise CronParseError(expression, field, f"unrecognised value {token!r}")
    if not low <= value <= high:
        raise CronParseError(
            expression, field, f"value {value} is outside {low}-{high}"
        )
    return value


def _parse_step(text: str, field: str, expression: str) -> int:
    if not text.isdigit():
        raise CronParseError(expression, field, f"step {text!r} is not a number")
    step = int(text)
    if step < 1:
        raise CronParseError(expression, field, "step must be at least 1")
    return step


def _parse_part(part: str, field: str, expression: str) -> set[int]:
    """Expand one comma-separated element of a field."""
    low, high, _ = _BOUNDS[field]
    if not part:
        raise CronParseError(expression, field, "empty list element")

    base, slash, step_text = part.partition("/")
    if slash and "/" in step_text:
        raise CronParseError(expression, field, f"malformed step in {part!r}")
    step = _parse_step(step_text, field, expression) if slash else 1

    if base == "*":
        first, last = low, high
    elif "-" in base:
        start_text, dash, end_text = base.partition("-")
        if not start_text or not end_text or "-" in end_text:
            raise CronParseError(expression, field, f"malformed range {base!r}")
        first = _parse_value(start_text, field, expression)
        last = _parse_value(end_text, field, expression)
        if first > last:
            raise CronParseError(
                expression, field, f"range start {first} is greater than end {last}"
            )
    else:
        if not base:
            raise CronParseError(expression, field, f"malformed step {part!r}")
        first = _parse_value(base, field, expression)
        # ``a/n`` means every n-th value from a up to the field maximum.
        last = high if slash else first
    return set(range(first, last + 1, step))


def parse_field(text: str, field: str, expression: str | None = None) -> frozenset[int]:
    """Return the set of values a single cron field matches.

    ``field`` must be one of :data:`FIELD_NAMES`.  The values are returned
    as written, except that day-of-week ``7`` becomes ``0``.

    Raises:
        TypeError: if ``text`` is not a string.
        CronParseError: for an unknown field name, an empty field, a zero
            step, a reversed or malformed range, an unknown name or a value
            outside the field bounds.
    """
    if not isinstance(text, str):
        raise TypeError("cron field must be a string")
    if field not in _BOUNDS:
        raise ValueError(f"unknown cron field name {field!r}")
    source = text if expression is None else expression
    if not text:
        raise CronParseError(source, field, "field is empty")

    values: set[int] = set()
    for part in text.split(","):
        values.update(_parse_part(part, field, source))
    if field == "day_of_week" and 7 in values:
        values.discard(7)
        values.add(0)
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression into a :class:`CronSchedule`.

    Raises:
        TypeError: if ``expression`` is not a string.
        CronParseError: if the expression does not have exactly five
            whitespace-separated fields, or any field is malformed.
    """
    if not isinstance(expression, str):
        raise TypeError("cron expression must be a string")
    fields = expression.split()
    if len(fields) != len(FIELD_NAMES):
        raise CronParseError(
            expression,
            None,
            f"expected {len(FIELD_NAMES)} fields, found {len(fields)}",
        )
    parsed = {
        name: parse_field(text, name, expression)
        for name, text in zip(FIELD_NAMES, fields)
    }
    return CronSchedule(
        expression=" ".join(fields),
        minutes=parsed["minute"],
        hours=parsed["hour"],
        days_of_month=parsed["day_of_month"],
        months=parsed["month"],
        days_of_week=parsed["day_of_week"],
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def ensure_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime.

    Naive datetimes are assumed to be UTC.

    Raises:
        TypeError: if ``moment`` is not a datetime.
        ValueError: if ``moment`` is aware with a non-zero UTC offset.
    """
    if not isinstance(moment, datetime):
        raise TypeError("moment must be a datetime")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    offset = moment.utcoffset()
    if offset != timedelta(0):
        raise ValueError("datetime must be UTC (zero offset)")
    return moment.astimezone(UTC)


def _day_matches(schedule: CronSchedule, day: date) -> bool:
    """Return whether ``day`` satisfies the month and day fields of ``schedule``."""
    if day.month not in schedule.months:
        return False
    in_dom = day.day in schedule.days_of_month
    in_dow = day.isoweekday() % 7 in schedule.days_of_week
    if schedule.dom_restricted and schedule.dow_restricted:
        return in_dom or in_dow
    return in_dom and in_dow


def _iter_from(schedule: CronSchedule, start: datetime) -> Iterable[datetime]:
    """Yield fire times ``>= start`` in ascending order.

    ``start`` must be an aware UTC datetime; seconds and microseconds are
    ignored by first rounding ``start`` up to the next whole minute.
    """
    if start.second or start.microsecond:
        start = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
    hours = sorted(schedule.hours)
    minutes = sorted(schedule.minutes)
    first_day = start.date()
    for offset in range(_SEARCH_DAYS):
        try:
            day = first_day + timedelta(days=offset)
        except OverflowError:
            return
        if not _day_matches(schedule, day):
            continue
        for hour in hours:
            if offset == 0 and hour < start.hour:
                continue
            for minute in minutes:
                if offset == 0 and hour == start.hour and minute < start.minute:
                    continue
                yield datetime(
                    day.year, day.month, day.day, hour, minute, tzinfo=UTC
                )


def next_fire_times(
    schedule: CronSchedule, after: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` fire times strictly after ``after``.

    Times are whole minutes in UTC, in ascending order.  Fewer than
    ``count`` results are returned only when the schedule cannot fire again
    within about 400 years or before year 9999 (for example ``0 0 30 2 *``).

    Raises:
        TypeError: if ``schedule`` is not a :class:`CronSchedule` or
            ``after`` is not a datetime; ``count`` must be an ``int``.
        ValueError: if ``count`` is negative or ``after`` is aware with a
            non-zero UTC offset.
    """
    if not isinstance(schedule, CronSchedule):
        raise TypeError("schedule must be a CronSchedule")
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an int")
    if count < 0:
        raise ValueError("count must not be negative")
    moment = ensure_utc(after)
    # strictly after ``moment``: start at the next whole minute
    start = moment.replace(second=0, microsecond=0) + timedelta(minutes=1)
    results: list[datetime] = []
    if count == 0:
        return results
    for fire in _iter_from(schedule, start):
        results.append(fire)
        if len(results) == count:
            break
    return results


def fire_times_between(
    schedule: CronSchedule, start: datetime, end: datetime
) -> list[datetime]:
    """Return fire times ``t`` with ``start <= t < end`` in UTC.

    Raises:
        TypeError: if ``schedule`` is not a :class:`CronSchedule` or a bound
            is not a datetime.
        ValueError: if a bound is aware with a non-zero UTC offset, or
            ``end`` is earlier than ``start``.
    """
    if not isinstance(schedule, CronSchedule):
        raise TypeError("schedule must be a CronSchedule")
    lower = ensure_utc(start)
    upper = ensure_utc(end)
    if upper < lower:
        raise ValueError("end must not be earlier than start")
    results: list[datetime] = []
    for fire in _iter_from(schedule, lower):
        if fire >= upper:
            break
        results.append(fire)
    return results
