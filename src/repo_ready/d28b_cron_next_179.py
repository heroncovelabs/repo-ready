"""Evaluate standard 5-field cron expressions to next-fire UTC timestamps.

Pure standard library.  An expression has five whitespace-separated fields::

    minute(0-59) hour(0-23) day-of-month(1-31) month(1-12) day-of-week(0-7)

Each field is a comma-separated list of items.  An item is ``*``, a single
value, a range ``a-b``, optionally followed by a step ``/n`` (``*/n`` and
``a/n`` run from the start of the field to its maximum, ``a-b/n`` within the
range).  Month names (``jan``..``dec``) and day names (``sun``..``sat``) are
accepted case-insensitively.  Day-of-week ``7`` is Sunday, like ``0``.

Day matching follows the classic cron rule: when either day field starts with
``*`` both must match; otherwise a day matches when either field does.

All times are timezone-aware datetimes, converted to UTC.  Results are whole
minutes strictly after the given instant, so evaluation is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronSpec",
    "cron_next",
    "cron_next_many",
    "parse_cron",
]

#: Search horizon in years; covers every leap-day/weekday combination.
SEARCH_YEARS = 400

_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1
    )
}
_DOW_NAMES = {name: index for index, name in enumerate(("sun", "mon", "tue", "wed", "thu", "fri", "sat"))}

# (field name, minimum, maximum, names)
_FIELDS = (
    ("minute", 0, 59, {}),
    ("hour", 0, 23, {}),
    ("day-of-month", 1, 31, {}),
    ("month", 1, 12, _MONTH_NAMES),
    ("day-of-week", 0, 7, _DOW_NAMES),
)


@dataclass(frozen=True)
class CronSpec:
    """A parsed cron expression: the allowed values of each field.

    ``day_of_month_star`` and ``day_of_week_star`` record whether the field
    started with ``*``, which decides how the two day fields combine.
    """

    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    day_of_month_star: bool
    day_of_week_star: bool


def _is_digits(text: str) -> bool:
    return text.isascii() and text.isdigit()


def _parse_value(token: str, names: dict[str, int], field: str) -> int:
    if _is_digits(token):
        return int(token)
    lowered = token.lower()
    if lowered in names:
        return names[lowered]
    raise ValueError(f"invalid {field} value {token!r}")


def _parse_item(item: str, low: int, high: int, names: dict[str, int], field: str) -> set[int]:
    base, slash, step_text = item.partition("/")
    if slash:
        if not _is_digits(step_text) or int(step_text) < 1:
            raise ValueError(f"invalid step in {field} field: {item!r}")
        step = int(step_text)
    else:
        step = 1

    if base == "*":
        start, end = low, high
    elif "-" in base:
        first, _, last = base.partition("-")
        start = _parse_value(first, names, field)
        end = _parse_value(last, names, field)
        if start > end:
            raise ValueError(f"descending range in {field} field: {item!r}")
    else:
        start = _parse_value(base, names, field)
        # "a/n" runs from a to the field maximum; a bare value is a single value.
        end = high if slash else start

    if not (low <= start <= high and low <= end <= high):
        raise ValueError(f"{field} value out of range {low}-{high}: {item!r}")

    values = set(range(start, end + 1, step))
    if field == "day-of-week":
        values = {0 if value == 7 else value for value in values}
    return values


def _parse_field(text: str, index: int) -> frozenset[int]:
    name, low, high, names = _FIELDS[index]
    if not text:
        raise ValueError(f"empty {name} field")
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise ValueError(f"empty item in {name} field: {text!r}")
        values |= _parse_item(item, low, high, names, name)
    return frozenset(values)


def parse_cron(expression: str) -> CronSpec:
    """Parse a 5-field cron expression; raise ``ValueError`` if malformed."""
    if not isinstance(expression, str):
        raise ValueError(f"cron expression must be a str, got {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError(f"cron expression needs 5 fields, got {len(fields)}: {expression!r}")
    minutes, hours, dom, months, dow = (_parse_field(text, i) for i, text in enumerate(fields))
    return CronSpec(
        minutes=minutes,
        hours=hours,
        days_of_month=dom,
        months=months,
        days_of_week=dow,
        day_of_month_star=fields[2].startswith("*"),
        day_of_week_star=fields[4].startswith("*"),
    )


def _to_utc(after: object) -> datetime:
    if not isinstance(after, datetime):
        raise ValueError(f"'after' must be a datetime, got {type(after).__name__}")
    if after.tzinfo is None or after.utcoffset() is None:
        raise ValueError("'after' must be timezone-aware")
    try:
        return after.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        raise ValueError("'after' is out of range once converted to UTC") from None


def _day_matches(spec: CronSpec, moment: datetime) -> bool:
    dom_ok = moment.day in spec.days_of_month
    dow_ok = moment.isoweekday() % 7 in spec.days_of_week
    if spec.day_of_month_star or spec.day_of_week_star:
        return dom_ok and dow_ok
    return dom_ok or dow_ok


def _next_fire(spec: CronSpec, after: datetime) -> datetime:
    """First matching whole minute strictly after the UTC instant ``after``."""
    limit_year = after.year + SEARCH_YEARS
    try:
        moment = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
        while moment.year <= limit_year:
            if moment.month not in spec.months:
                year, month = (moment.year + 1, 1) if moment.month == 12 else (moment.year, moment.month + 1)
                moment = datetime(year, month, 1, tzinfo=timezone.utc)
            elif not _day_matches(spec, moment):
                moment = datetime(moment.year, moment.month, moment.day, tzinfo=timezone.utc) + timedelta(days=1)
            elif moment.hour not in spec.hours:
                moment = moment.replace(minute=0) + timedelta(hours=1)
            elif moment.minute not in spec.minutes:
                moment = moment + timedelta(minutes=1)
            else:
                return moment
    except OverflowError:
        raise ValueError("no fire time representable in datetime range") from None
    raise ValueError(f"expression never fires within {SEARCH_YEARS} years")


def cron_next(expression: str, after: datetime) -> datetime:
    """Return the first UTC fire time strictly after ``after``.

    ``after`` must be a timezone-aware datetime.  Raises ``ValueError`` for a
    malformed expression, a naive or non-datetime ``after``, or an expression
    that never fires (for example February 30th).
    """
    spec = parse_cron(expression)
    return _next_fire(spec, _to_utc(after))


def cron_next_many(expression: str, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` UTC fire times after ``after``, in order."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError(f"count must be an int, got {type(count).__name__}")
    if count < 0:
        raise ValueError(f"count must not be negative, got {count}")
    spec = parse_cron(expression)
    moment = _to_utc(after)
    results: list[datetime] = []
    for _ in range(count):
        moment = _next_fire(spec, moment)
        results.append(moment)
    return results

