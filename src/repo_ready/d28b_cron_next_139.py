"""Evaluate standard 5-field cron expressions into deterministic UTC fire times.

Pure standard library.  An expression has five whitespace-separated fields::

    minute (0-59)  hour (0-23)  day-of-month (1-31)  month (1-12 or jan-dec)
    day-of-week (0-7, 0 and 7 are Sunday, or sun-sat)

Each field accepts ``*``, single values, ``a-b`` ranges, ``a-b/n`` or ``*/n``
steps, ``a/n`` (from ``a`` to the field maximum) and comma-separated lists.
Names are case-insensitive.

Day matching follows the classic cron rule: when both day-of-month and
day-of-week are restricted (do not start with ``*``), a day matches if either
of them matches; otherwise the restricted one alone decides.

:func:`cron_next` returns the fire times strictly after a timezone-aware
instant, expressed in UTC.  Naive datetimes are rejected because their meaning
is ambiguous.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

__all__ = [
    "MAX_COUNT",
    "MAX_EXPRESSION_LENGTH",
    "CronError",
    "CronSpec",
    "cron_next",
    "parse_cron",
]

MAX_COUNT = 10_000
MAX_EXPRESSION_LENGTH = 256
# Enough days to cover any day-of-month/month combination that can occur,
# including Feb 29 across a century year (an 8-year gap).
SEARCH_HORIZON_DAYS = 9 * 366

_UTC = timezone.utc
_NUMBER_RE = re.compile(r"[0-9]+")
_NAME_RE = re.compile(r"[A-Za-z]{3}")

_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}
_WEEKDAY_NAMES = {
    name: index
    for index, name in enumerate(("sun", "mon", "tue", "wed", "thu", "fri", "sat"))
}

# (field name, minimum, maximum, name table or None)
_FIELDS: tuple[tuple[str, int, int, dict[str, int] | None], ...] = (
    ("minute", 0, 59, None),
    ("hour", 0, 23, None),
    ("day-of-month", 1, 31, None),
    ("month", 1, 12, _MONTH_NAMES),
    ("day-of-week", 0, 7, _WEEKDAY_NAMES),
)


class CronError(ValueError):
    """Raised for malformed expressions, invalid arguments or unreachable times."""


@dataclass(frozen=True)
class CronSpec:
    """A parsed cron expression.

    ``minutes``, ``hours``, ``days_of_month``, ``months`` and ``days_of_week``
    are sorted tuples of the allowed values (day-of-week uses 0 for Sunday
    through 6 for Saturday).  ``dom_restricted`` and ``dow_restricted`` record
    whether the day-of-month or day-of-week field was given explicitly.
    """

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool


def _parse_value(token: str, name: str, low: int, high: int, names: dict[str, int] | None) -> int:
    if _NUMBER_RE.fullmatch(token):
        value = int(token)
    elif names is not None and _NAME_RE.fullmatch(token) and token.lower() in names:
        value = names[token.lower()]
    else:
        raise CronError(f"invalid {name} value {token!r}")
    if not low <= value <= high:
        raise CronError(f"{name} value {value} is outside {low}-{high}")
    return value


def _parse_field(text: str, name: str, low: int, high: int, names: dict[str, int] | None) -> set[int]:
    if not text:
        raise CronError(f"empty {name} field")
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronError(f"empty list item in {name} field {text!r}")
        base, slash, step_text = item.partition("/")
        if slash:
            if not _NUMBER_RE.fullmatch(step_text):
                raise CronError(f"invalid step {step_text!r} in {name} field")
            step = int(step_text)
            if step < 1:
                raise CronError(f"step must be at least 1 in {name} field")
        else:
            step = 1

        if base == "*":
            start, end = low, high
        elif "-" in base:
            left, dash, right = base.partition("-")
            if not dash or not left or not right or "-" in right:
                raise CronError(f"invalid range {base!r} in {name} field")
            start = _parse_value(left, name, low, high, names)
            end = _parse_value(right, name, low, high, names)
            if start > end:
                raise CronError(f"range {base!r} is reversed in {name} field")
        else:
            start = _parse_value(base, name, low, high, names)
            # ``a/n`` means from ``a`` to the field maximum, as in classic cron.
            end = high if slash else start
        values.update(range(start, end + 1, step))
    return values


def parse_cron(expression: str) -> CronSpec:
    """Parse a 5-field cron expression into a :class:`CronSpec`.

    Raises :class:`CronError` for a non-string, an over-long expression, a
    field count other than five, or any malformed or out-of-range field.
    """
    if type(expression) is not str:
        raise CronError(f"expression must be a str, not {type(expression).__name__}")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise CronError(f"expression longer than {MAX_EXPRESSION_LENGTH} characters")
    fields = expression.split()
    if len(fields) != 5:
        raise CronError(f"expected 5 fields, got {len(fields)}")

    parsed = [
        _parse_field(text, name, low, high, names)
        for text, (name, low, high, names) in zip(fields, _FIELDS)
    ]
    weekdays = {0 if value == 7 else value for value in parsed[4]}
    return CronSpec(
        minutes=tuple(sorted(parsed[0])),
        hours=tuple(sorted(parsed[1])),
        days_of_month=tuple(sorted(parsed[2])),
        months=tuple(sorted(parsed[3])),
        days_of_week=tuple(sorted(weekdays)),
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _to_utc(after: object) -> datetime:
    if not isinstance(after, datetime):
        raise CronError(f"after must be a datetime, not {type(after).__name__}")
    if after.tzinfo is None or after.utcoffset() is None:
        raise CronError("after must be timezone-aware")
    return after.astimezone(_UTC)


def _day_matches(spec: CronSpec, day: date) -> bool:
    if day.month not in spec.months:
        return False
    dom_ok = day.day in spec.days_of_month
    dow_ok = day.isoweekday() % 7 in spec.days_of_week
    if spec.dom_restricted and spec.dow_restricted:
        return dom_ok or dow_ok
    if spec.dom_restricted:
        return dom_ok
    if spec.dow_restricted:
        return dow_ok
    return True


def cron_next(expression: str, after: datetime, count: int = 1) -> tuple[datetime, ...]:
    """Return the next ``count`` fire times strictly after ``after``, in UTC.

    ``after`` must be a timezone-aware :class:`datetime`; seconds and
    microseconds are ignored, so an instant at ``10:00:30`` first considers
    ``10:01``.  Results are ascending and unique.  ``count`` must be an integer
    from 1 to :data:`MAX_COUNT`.

    Raises :class:`CronError` for invalid arguments, or when fewer than
    ``count`` fire times exist within about nine years (for example
    ``0 0 31 2 *``) or within the representable datetime range.
    """
    spec = parse_cron(expression)
    start = _to_utc(after)
    if type(count) is not int:
        raise CronError(f"count must be an int, not {type(count).__name__}")
    if not 1 <= count <= MAX_COUNT:
        raise CronError(f"count must be between 1 and {MAX_COUNT}, got {count}")

    results: list[datetime] = []
    try:
        base = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
        first_day = base.date()
        for offset in range(SEARCH_HORIZON_DAYS):
            day = first_day + timedelta(days=offset)
            if not _day_matches(spec, day):
                continue
            for hour in spec.hours:
                for minute in spec.minutes:
                    candidate = datetime(
                        day.year, day.month, day.day, hour, minute, tzinfo=_UTC
                    )
                    if candidate < base:
                        continue
                    results.append(candidate)
                    if len(results) == count:
                        return tuple(results)
    except OverflowError:
        pass
    raise CronError(
        f"only {len(results)} of {count} requested fire times exist within the search range"
    )
