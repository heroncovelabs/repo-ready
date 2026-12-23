"""Parse strict 5-field cron expressions and iterate their UTC fire times.

Pure standard library.  :func:`parse_cron` accepts an expression made of five
whitespace-separated fields, in order ``minute hour dom month dow``:

- ``minute`` 0-59, ``hour`` 0-23, ``dom`` (day of month) 1-31;
- ``month`` 1-12 or the names ``jan``..``dec`` (case-insensitive);
- ``dow`` (day of week) 0-7 or the names ``sun``..``sat``; both 0 and 7 mean
  Sunday.

Each field is a comma-separated list of items.  An item is ``*``, a single
value ``a``, a range ``a-b`` (``a <= b``), or any of these with a step ``/n``
(``n >= 1``).  ``*/n`` steps through the full range and ``a/n`` steps from
``a`` to the maximum of the field.

Day matching uses standard cron union semantics: when both ``dom`` and ``dow``
are restricted (neither starts with ``*``), a day matches if either matches;
otherwise the restricted one (or both) must match.

:func:`iter_fire_times` yields matching instants strictly after a start
instant, as timezone-aware UTC datetimes on whole minutes.  Naive datetimes
are taken to be UTC; aware ones are converted to UTC.  The search covers at
most :data:`SEARCH_YEARS` years past the start, so impossible schedules such as
``0 0 30 2 *`` simply yield nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import islice

__all__ = [
    "FIELD_NAMES",
    "SEARCH_YEARS",
    "CronParseError",
    "CronSchedule",
    "as_utc_datetime",
    "iter_fire_times",
    "next_fire_times",
    "parse_cron",
]

FIELD_NAMES = ("minute", "hour", "dom", "month", "dow")

#: How many years past the start the fire-time search looks.  400 years is one
#: full Gregorian leap cycle, so every satisfiable schedule is found.
SEARCH_YEARS = 400

_BOUNDS = {
    "minute": (0, 59),
    "hour": (0, 23),
    "dom": (1, 31),
    "month": (1, 12),
    "dow": (0, 7),
}

_NAMES = {
    "month": {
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
    },
    "dow": {
        "sun": 0,
        "mon": 1,
        "tue": 2,
        "wed": 3,
        "thu": 4,
        "fri": 5,
        "sat": 6,
    },
}

_DIGITS = "0123456789"


class CronParseError(ValueError):
    """Structured parse failure carrying the field, offending token and reason."""

    def __init__(self, field: str, token: str, reason: str) -> None:
        super().__init__(f"{field}: {reason} in {token!r}")
        self.field = field
        self.token = token
        self.reason = reason


@dataclass(frozen=True)
class CronSchedule:
    """A parsed expression; every set holds the concrete values it allows.

    ``dows`` is normalised to 0-6 (Sunday is 0).  ``dom_star`` and ``dow_star``
    record whether the field was written with a leading ``*``.
    """

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    doms: frozenset[int]
    months: frozenset[int]
    dows: frozenset[int]
    dom_star: bool
    dow_star: bool


def _field_value(field: str, token: str, text: str) -> int:
    names = _NAMES.get(field)
    lowered = text.lower()
    if names is not None and lowered in names:
        value = names[lowered]
    elif text and all(char in _DIGITS for char in text):
        value = int(text)
    else:
        raise CronParseError(field, token, "expected a number or a name")
    lo, hi = _BOUNDS[field]
    if not lo <= value <= hi:
        raise CronParseError(field, token, f"value {value} outside {lo}-{hi}")
    return value


def _step_value(field: str, token: str, text: str) -> int:
    if not text or not all(char in _DIGITS for char in text):
        raise CronParseError(field, token, "step must be a positive integer")
    step = int(text)
    if step == 0:
        raise CronParseError(field, token, "step must be a positive integer")
    return step


def _parse_field(field: str, text: str) -> frozenset[int]:
    if text == "":
        raise CronParseError(field, text, "empty field")
    lo, hi = _BOUNDS[field]
    found: set[int] = set()
    for item in text.split(","):
        if item == "":
            raise CronParseError(field, text, "empty list item")
        base, slash, step_text = item.partition("/")
        if slash and "/" in step_text:
            raise CronParseError(field, item, "more than one step")
        step = _step_value(field, item, step_text) if slash else 1
        if base == "*":
            first, last = lo, hi
        elif "-" in base:
            left, _, right = base.partition("-")
            first = _field_value(field, item, left)
            last = _field_value(field, item, right)
            if first > last:
                raise CronParseError(
                    field, item, f"range start {first} is after end {last}"
                )
        else:
            first = _field_value(field, item, base)
            last = hi if slash else first
        found.update(range(first, last + 1, step))
    if field == "dow":
        found = {value % 7 for value in found}
    return frozenset(found)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression, raising :class:`CronParseError` if malformed."""
    if not isinstance(expression, str):
        raise CronParseError("expression", repr(expression), "must be a string")
    parts = expression.split()
    if len(parts) != len(FIELD_NAMES):
        raise CronParseError(
            "expression",
            expression,
            f"expected {len(FIELD_NAMES)} fields, got {len(parts)}",
        )
    values = {
        name: _parse_field(name, text) for name, text in zip(FIELD_NAMES, parts)
    }
    return CronSchedule(
        expression=" ".join(parts),
        minutes=values["minute"],
        hours=values["hour"],
        doms=values["dom"],
        months=values["month"],
        dows=values["dow"],
        dom_star=parts[2].startswith("*"),
        dow_star=parts[4].startswith("*"),
    )


def as_utc_datetime(value: datetime) -> datetime:
    """Return ``value`` as an aware UTC datetime; naive values are assumed UTC."""
    if not isinstance(value, datetime):
        raise TypeError(f"expected a datetime, got {type(value).__name__}")
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _day_matches(schedule: CronSchedule, day: date) -> bool:
    dom_ok = day.day in schedule.doms
    dow_ok = (day.isoweekday() % 7) in schedule.dows
    if schedule.dom_star or schedule.dow_star:
        return dom_ok and dow_ok
    return dom_ok or dow_ok


def iter_fire_times(schedule: CronSchedule, start: datetime):
    """Yield UTC fire times strictly after ``start``, in ascending order, lazily."""
    if not isinstance(schedule, CronSchedule):
        raise TypeError("schedule must be a CronSchedule from parse_cron")
    origin = as_utc_datetime(start)
    first = origin.replace(second=0, microsecond=0) + timedelta(minutes=1)
    hours = sorted(schedule.hours)
    minutes = sorted(schedule.minutes)
    last_year = min(first.year + SEARCH_YEARS, 9999)
    last_day = date(last_year, 12, 31)
    day = first.date()
    while day <= last_day:
        if day.month in schedule.months and _day_matches(schedule, day):
            for hour in hours:
                for minute in minutes:
                    candidate = datetime(
                        day.year,
                        day.month,
                        day.day,
                        hour,
                        minute,
                        tzinfo=timezone.utc,
                    )
                    if candidate >= first:
                        yield candidate
        if day == last_day:
            break
        day += timedelta(days=1)


def next_fire_times(schedule: CronSchedule, start: datetime, count: int) -> list[datetime]:
    """Return up to ``count`` fire times strictly after ``start``.

    The list is shorter than ``count`` only when the schedule has no further
    fire time within :data:`SEARCH_YEARS` years.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError(f"count must be an integer, got {count!r}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    return list(islice(iter_fire_times(schedule, start), count))
