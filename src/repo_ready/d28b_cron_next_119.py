"""Evaluate standard 5-field cron expressions into next-fire UTC timestamps.

Pure standard library (variant d28b-119).  An expression has five
whitespace-separated fields, in order::

    minute (0-59)  hour (0-23)  day-of-month (1-31)  month (1-12 or jan-dec)
    day-of-week (0-7 or sun-sat, where 0 and 7 are Sunday)

Each field accepts ``*``, a value, a range ``a-b``, a list ``a,b,c`` of those,
and a step ``*/n`` or ``a-b/n``.  Day-of-month and day-of-week follow the
classic cron rule: when neither field starts with ``*`` a day matches if
either field matches; otherwise both must match.

:func:`parse_cron` returns a frozen :class:`CronSchedule` with sorted tuples,
so equal expressions always compare equal.  :func:`cron_next` returns the first
whole minute strictly after a timezone-aware instant, in UTC.  The search is
deterministic and bounded: the calendar repeats every 400 years, so an
expression that does not fire within that span (for example ``0 0 31 2 *``)
raises :class:`ValueError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

__all__ = [
    "CronSchedule",
    "cron_next",
    "cron_next_times",
    "parse_cron",
]

UTC = timezone.utc

_FIELD_NAMES = ("minute", "hour", "day-of-month", "month", "day-of-week")
# Inclusive (low, high) bounds per field.  Day-of-week accepts 7 as Sunday.
_BOUNDS = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))
_MONTH_NAMES = {
    name: i + 1
    for i, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
    )
}
_DOW_NAMES = {name: i for i, name in enumerate(("sun", "mon", "tue", "wed", "thu", "fri", "sat"))}
_NAMES = (None, None, None, _MONTH_NAMES, _DOW_NAMES)
# The Gregorian calendar repeats every 400 years (146097 days).
_SEARCH_DAYS = 146097


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression.

    Each field is a sorted tuple of the values it allows.  ``days_of_week``
    uses 0-6 with 0 as Sunday (7 is folded into 0).  ``dom_star`` and
    ``dow_star`` record whether the raw field started with ``*``, which selects
    the AND rather than the OR day-matching rule.
    """

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_star: bool
    dow_star: bool


def _parse_int(text: str, index: int, source: str) -> int:
    if not text or not all("0" <= ch <= "9" for ch in text):
        raise ValueError(f"invalid {_FIELD_NAMES[index]} value {text!r} in {source!r}")
    return int(text)


def _parse_value(text: str, index: int, source: str) -> int:
    names = _NAMES[index]
    if names is not None and text.lower() in names:
        return names[text.lower()]
    return _parse_int(text, index, source)


def _parse_field(text: str, index: int, source: str) -> tuple[int, ...]:
    low_bound, high_bound = _BOUNDS[index]
    name = _FIELD_NAMES[index]
    if not text:
        raise ValueError(f"empty {name} field in {source!r}")
    values: set[int] = set()
    for part in text.split(","):
        if not part:
            raise ValueError(f"empty list item in {name} field {text!r} of {source!r}")
        base, slash, step_text = part.partition("/")
        if slash:
            step = _parse_int(step_text, index, source)
            if step < 1:
                raise ValueError(f"step must be at least 1 in {name} field {text!r}")
        else:
            step = 1
        if base == "*":
            start, end = low_bound, high_bound
        elif "-" in base:
            left, _, right = base.partition("-")
            start = _parse_value(left, index, source)
            end = _parse_value(right, index, source)
            if start > end:
                raise ValueError(f"range {base!r} is reversed in {name} field of {source!r}")
        else:
            start = _parse_value(base, index, source)
            # ``a/n`` means every n-th value from a up to the field maximum.
            end = high_bound if slash else start
        if start < low_bound or end > high_bound:
            raise ValueError(
                f"{name} value out of range {low_bound}-{high_bound} in {source!r}"
            )
        values.update(range(start, end + 1, step))
    if index == 4:
        values = {value % 7 for value in values}
    return tuple(sorted(values))


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression.

    Raises:
        TypeError: if ``expression`` is not a ``str``.
        ValueError: if the expression is empty, does not have exactly five
            fields, or any field is malformed or out of range.
    """
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be str, not {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError(f"cron expression must have 5 fields, got {len(fields)}: {expression!r}")
    parsed = [_parse_field(text, index, expression) for index, text in enumerate(fields)]
    return CronSchedule(
        minutes=parsed[0],
        hours=parsed[1],
        days_of_month=parsed[2],
        months=parsed[3],
        days_of_week=parsed[4],
        dom_star=fields[2].startswith("*"),
        dow_star=fields[4].startswith("*"),
    )


def _as_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError(f"expected datetime, not {type(moment).__name__}")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    try:
        return moment.astimezone(UTC)
    except OverflowError as exc:
        raise ValueError("datetime is out of range when converted to UTC") from exc


def _day_matches(schedule: CronSchedule, day: date) -> bool:
    dom_ok = day.day in schedule.days_of_month
    cron_dow = (day.weekday() + 1) % 7
    dow_ok = cron_dow in schedule.days_of_week
    if schedule.dom_star or schedule.dow_star:
        return dom_ok and dow_ok
    return dom_ok or dow_ok


def _next_after(schedule: CronSchedule, after: datetime) -> datetime:
    # First whole minute strictly after ``after``.
    try:
        start = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    except OverflowError as exc:
        raise ValueError("no fire time after the largest representable datetime") from exc
    day = start.date()
    first_minute_of_day = start.hour * 60 + start.minute
    for _ in range(_SEARCH_DAYS):
        if day.month in schedule.months and _day_matches(schedule, day):
            for hour in schedule.hours:
                for minute in schedule.minutes:
                    if hour * 60 + minute < first_minute_of_day and day == start.date():
                        continue
                    return datetime.combine(day, time(hour, minute), tzinfo=UTC)
        if day == date.max:
            break
        day += timedelta(days=1)
        first_minute_of_day = 0
    raise ValueError("cron expression has no fire time within the search range")


def cron_next(expression: str, after: datetime) -> datetime:
    """Return the first UTC minute strictly after ``after`` matching ``expression``.

    ``after`` must be timezone-aware; it is converted to UTC first.  Seconds
    and microseconds of ``after`` are discarded before searching, so an instant
    exactly on a matching minute yields the following match.

    Raises:
        TypeError: if ``expression`` is not ``str`` or ``after`` not ``datetime``.
        ValueError: if the expression is malformed, ``after`` is naive, or no
            fire time exists in the search range.
    """
    schedule = parse_cron(expression)
    return _next_after(schedule, _as_utc(after))


def cron_next_times(expression: str, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` fire times strictly after ``after``, in ascending order.

    Raises:
        TypeError: if ``count`` is not an ``int`` (``bool`` is rejected), or the
            other arguments have the wrong type.
        ValueError: if ``count`` is negative, or the expression is invalid.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be int, not {type(count).__name__}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    schedule = parse_cron(expression)
    results: list[datetime] = []
    current = _as_utc(after)
    for _ in range(count):
        fire = _next_after(schedule, current)
        results.append(fire)
        current = fire
    return results
