"""Strict 5-field cron parser with deterministic UTC fire-time iteration.

Pure standard library.  :func:`parse_cron` accepts an expression made of five
whitespace-separated fields, in order: minute (0-59), hour (0-23), day of month
(1-31), month (1-12, or ``jan``..``dec``) and day of week (0-7, where 0 and 7
are Sunday, or ``sun``..``sat``).

Each field is a comma-separated list of items.  An item is one of:

- ``*``: every value in the field's range;
- ``n``: a single value;
- ``a-b``: an inclusive range, requiring ``a <= b``;
- ``*/s``, ``a/s`` or ``a-b/s``: a step ``s >= 1`` over the range.  ``a/s``
  means ``a`` up to the field maximum.

Malformed input raises :class:`CronParseError` (a ``ValueError``) carrying the
``field`` name, the offending ``token`` and a short ``reason``.

Day matching uses standard cron semantics: when both day-of-month and
day-of-week are restricted (neither starts with ``*``), a day matches if
either field matches; otherwise the restricted field alone decides.

Fire times are minute-aligned.  :func:`next_fire_times` returns the next N
times strictly after a start instant; :func:`fire_times_between` returns the
times ``start <= t < end``.  Aware datetimes must be UTC and the results are
returned aware in UTC; naive datetimes are treated as UTC and returned naive.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

__all__ = [
    "CronParseError",
    "CronSpec",
    "fire_times_between",
    "next_fire_times",
    "parse_cron",
]

FIELD_NAMES = ("minute", "hour", "dom", "month", "dow")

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

WEEKDAY_NAMES = {
    "sun": 0,
    "mon": 1,
    "tue": 2,
    "wed": 3,
    "thu": 4,
    "fri": 5,
    "sat": 6,
}

# Inclusive (low, high) bounds accepted for each field's literal values.
_BOUNDS = {
    "minute": (0, 59),
    "hour": (0, 23),
    "dom": (1, 31),
    "month": (1, 12),
    "dow": (0, 7),
}

# ``*`` in a field expands to this upper bound instead of the literal bound.
_STAR_HIGH = {"dow": 6}

_NAMES = {"month": MONTH_NAMES, "dow": WEEKDAY_NAMES}

# One full 400-year Gregorian cycle (146097 days) plus slack covers every
# day-of-month/day-of-week combination that can ever occur, e.g. Feb 29 on a
# Monday.  Impossible schedules such as Feb 31 yield no fire times.
_SEARCH_DAYS = 146097 + 366


class CronParseError(ValueError):
    """Structured parse error: which field failed, the token, and why."""

    def __init__(self, field: str, token: object, reason: str) -> None:
        self.field = field
        self.token = token
        self.reason = reason
        super().__init__(f"invalid {field} field {token!r}: {reason}")


@dataclass(frozen=True)
class CronSpec:
    """A parsed cron expression with sorted tuples of allowed values."""

    expression: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool


def _parse_value(field: str, token: str) -> int:
    if not token:
        raise CronParseError(field, token, "empty value")
    if token.isascii() and token.isdigit():
        value = int(token)
    else:
        names = _NAMES.get(field)
        if names is None or token.lower() not in names:
            hint = " or known name" if names is not None else ""
            raise CronParseError(field, token, f"not a number{hint}")
        return names[token.lower()]
    low, high = _BOUNDS[field]
    if not low <= value <= high:
        raise CronParseError(field, token, f"out of range {low}-{high}")
    return value


def _parse_item(field: str, item: str) -> set[int]:
    body, slash, step_text = item.partition("/")
    if slash:
        if not (step_text.isascii() and step_text.isdigit()):
            raise CronParseError(field, item, "step must be a positive integer")
        step = int(step_text)
        if step == 0:
            raise CronParseError(field, item, "zero step is not allowed")
    else:
        step = 1

    if not body:
        raise CronParseError(field, item, "empty list item")

    low, high = _BOUNDS[field]
    if body == "*":
        start, end = low, _STAR_HIGH.get(field, high)
    elif "-" in body:
        parts = body.split("-")
        if len(parts) != 2:
            raise CronParseError(field, item, "malformed range")
        start = _parse_value(field, parts[0])
        end = _parse_value(field, parts[1])
        if start > end:
            raise CronParseError(
                field, item, f"range start {start} is after end {end}"
            )
    else:
        start = _parse_value(field, body)
        end = high if slash else start

    values = range(start, end + 1, step)
    if field == "dow":
        return {value % 7 for value in values}
    return set(values)


def parse_cron(expression: str) -> CronSpec:
    """Parse a 5-field cron expression into a :class:`CronSpec`.

    Raises :class:`CronParseError` for a non-string, a field count other than
    five, empty list items, malformed ranges or steps, zero steps, unknown
    names and out-of-range values.
    """
    if not isinstance(expression, str):
        raise CronParseError("expression", expression, "must be a string")
    fields = expression.split()
    if len(fields) != len(FIELD_NAMES):
        raise CronParseError(
            "expression",
            expression,
            f"expected {len(FIELD_NAMES)} fields, got {len(fields)}",
        )

    parsed: dict[str, tuple[int, ...]] = {}
    for name, text in zip(FIELD_NAMES, fields):
        values: set[int] = set()
        for item in text.split(","):
            values |= _parse_item(name, item)
        parsed[name] = tuple(sorted(values))

    return CronSpec(
        expression=expression,
        minutes=parsed["minute"],
        hours=parsed["hour"],
        days_of_month=parsed["dom"],
        months=parsed["month"],
        days_of_week=parsed["dow"],
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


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
    return dom_ok and dow_ok


def _scan(spec: CronSpec, first: datetime, last: datetime) -> Iterator[datetime]:
    """Yield naive, minute-aligned fire times ``first <= t <= last`` in order."""
    day = first.date()
    while True:
        if datetime.combine(day, time(0, 0)) > last:
            return
        if _day_matches(spec, day):
            for hour in spec.hours:
                for minute in spec.minutes:
                    moment = datetime(day.year, day.month, day.day, hour, minute)
                    if moment < first:
                        continue
                    if moment > last:
                        return
                    yield moment
        day += timedelta(days=1)


def _to_naive_utc(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None:
        return value
    if value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be a UTC datetime")
    return value.replace(tzinfo=None)


def _from_naive(value: datetime, aware: bool) -> datetime:
    return value.replace(tzinfo=timezone.utc) if aware else value


def _floor_minute(value: datetime) -> datetime:
    return value.replace(second=0, microsecond=0)


def _check_spec(spec: object) -> None:
    if not isinstance(spec, CronSpec):
        raise TypeError("spec must be a CronSpec returned by parse_cron")


def next_fire_times(spec: CronSpec, start: datetime, count: int) -> list[datetime]:
    """Return up to ``count`` fire times strictly after ``start``.

    The result is shorter than ``count`` only when the expression never fires
    again within the search horizon (about 400 years), e.g. ``0 0 31 2 *``.
    """
    _check_spec(spec)
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an integer")
    if count < 0:
        raise ValueError("count must be non-negative")
    base = _to_naive_utc(start, "start")
    aware = start.tzinfo is not None
    if count == 0:
        return []
    first = _floor_minute(base) + timedelta(minutes=1)
    last = first + timedelta(days=_SEARCH_DAYS)
    result: list[datetime] = []
    for moment in _scan(spec, first, last):
        result.append(_from_naive(moment, aware))
        if len(result) == count:
            break
    return result


def fire_times_between(spec: CronSpec, start: datetime, end: datetime) -> list[datetime]:
    """Return every fire time ``t`` with ``start <= t < end``, in order."""
    _check_spec(spec)
    first_base = _to_naive_utc(start, "start")
    end_base = _to_naive_utc(end, "end")
    aware = start.tzinfo is not None
    if aware != (end.tzinfo is not None):
        raise ValueError("start and end must both be naive or both be UTC")
    if end_base <= first_base:
        return []
    first = _floor_minute(first_base)
    if first < first_base:
        first += timedelta(minutes=1)
    last = end_base - timedelta(microseconds=1)
    return [_from_naive(moment, aware) for moment in _scan(spec, first, last)]
