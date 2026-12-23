"""Strict 5-field cron parser with deterministic UTC fire-time iteration.

Pure standard library.  A cron expression has five whitespace-separated
fields, in this order:

- ``minute``: 0-59
- ``hour``: 0-23
- ``dom``: day of month, 1-31
- ``month``: 1-12, or ``jan`` .. ``dec`` (case-insensitive)
- ``dow``: day of week, 0-7 where 0 and 7 are Sunday, or ``sun`` .. ``sat``

Each field is a comma-separated list of items.  An item is one of ``*``,
``N``, ``N-M``, ``*/S``, ``N/S``, ``N-M/S`` where ``S`` is a step of at least
1.  ``N/S`` means ``N`` through the field maximum in steps of ``S``.

Day matching uses standard cron union semantics: when both ``dom`` and ``dow``
are restricted (neither starts with ``*``), a day matches if either field
matches; otherwise both must match.

:func:`parse_cron` raises :class:`CronParseError` with ``field``, ``value``
and ``reason`` attributes for every malformed input.
:func:`next_fire_times` returns the next fire instants strictly after a given
moment, as timezone-aware UTC datetimes with zero seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

__all__ = [
    "FIELD_NAMES",
    "SEARCH_HORIZON_YEARS",
    "CronParseError",
    "CronSpec",
    "next_fire_times",
    "parse_cron",
]

FIELD_NAMES = ("minute", "hour", "dom", "month", "dow")

#: How far ahead, in years, :func:`next_fire_times` searches before giving up.
SEARCH_HORIZON_YEARS = 40

_BOUNDS = {
    "minute": (0, 59),
    "hour": (0, 23),
    "dom": (1, 31),
    "month": (1, 12),
    "dow": (0, 7),
}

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
_NAMES = {"month": _MONTH_NAMES, "dow": _DOW_NAMES}


class CronParseError(ValueError):
    """A cron expression or field is malformed.

    Attributes:
        field: the field name (``"expression"`` for whole-expression errors).
        value: the offending text.
        reason: a short human-readable explanation.
    """

    def __init__(self, field: str, value: object, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(f"invalid {field} {value!r}: {reason}")


@dataclass(frozen=True)
class CronSpec:
    """A parsed cron expression as concrete value sets."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    doms: frozenset[int]
    months: frozenset[int]
    dows: frozenset[int]
    dom_star: bool
    dow_star: bool

    def matches_day(self, day: date) -> bool:
        """Return True when calendar ``day`` is a fire day for this spec."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.doms
        dow_ok = (day.isoweekday() % 7) in self.dows
        if self.dom_star or self.dow_star:
            return dom_ok and dow_ok
        return dom_ok or dow_ok


def _ascii_digits(token: str) -> bool:
    return token.isascii() and token.isdigit()


def _parse_value(field: str, token: str, expression_field: str) -> int:
    """Parse a single number or name for ``field``, range-checked."""
    lo, hi = _BOUNDS[field]
    names = _NAMES.get(field, {})
    lowered = token.lower()
    if lowered in names:
        return names[lowered]
    if not _ascii_digits(token):
        raise CronParseError(field, expression_field, f"{token!r} is not a number or name")
    value = int(token)
    if value < lo or value > hi:
        raise CronParseError(field, expression_field, f"{value} is outside {lo}-{hi}")
    return value


def _parse_step(field: str, token: str, expression_field: str) -> int:
    if not _ascii_digits(token):
        raise CronParseError(field, expression_field, f"step {token!r} is not a number")
    step = int(token)
    if step < 1:
        raise CronParseError(field, expression_field, "step must be at least 1")
    return step


def _parse_item(field: str, item: str, expression_field: str) -> set[int]:
    """Expand one comma-separated item of ``field`` into its values."""
    lo, hi = _BOUNDS[field]
    if item == "":
        raise CronParseError(field, expression_field, "empty list element")
    base, slash, step_text = item.partition("/")
    if slash and step_text == "":
        raise CronParseError(field, expression_field, "missing step after '/'")
    step = _parse_step(field, step_text, expression_field) if slash else 1
    if base == "*":
        start, end = lo, hi
    elif "-" in base:
        left, dash, right = base.partition("-")
        if left == "" or right == "" or "-" in right:
            raise CronParseError(field, expression_field, f"malformed range {base!r}")
        start = _parse_value(field, left, expression_field)
        end = _parse_value(field, right, expression_field)
        if end < start:
            raise CronParseError(field, expression_field, f"range {base!r} is reversed")
    else:
        start = _parse_value(field, base, expression_field)
        end = hi if slash else start
    values = set(range(start, end + 1, step))
    if field == "dow":
        values = {value % 7 for value in values}
    return values


def _parse_field(field: str, text: str) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        values |= _parse_item(field, item, text)
    return frozenset(values)


def parse_cron(expression: str) -> CronSpec:
    """Parse a 5-field cron expression into a :class:`CronSpec`.

    Raises:
        CronParseError: if the expression is not a string, does not have
            exactly five fields, or any field is malformed or out of range.
    """
    if not isinstance(expression, str):
        raise CronParseError("expression", expression, "must be a string")
    parts = expression.split()
    if len(parts) != len(FIELD_NAMES):
        raise CronParseError(
            "expression",
            expression,
            f"expected {len(FIELD_NAMES)} fields, got {len(parts)}",
        )
    values = {name: _parse_field(name, text) for name, text in zip(FIELD_NAMES, parts)}
    return CronSpec(
        expression=" ".join(parts),
        minutes=values["minute"],
        hours=values["hour"],
        doms=values["dom"],
        months=values["month"],
        dows=values["dow"],
        dom_star=parts[2].startswith("*"),
        dow_star=parts[4].startswith("*"),
    )


def next_fire_times(spec: CronSpec | str, after: datetime, count: int) -> list[datetime]:
    """Return up to ``count`` fire instants strictly after ``after``, in UTC.

    ``spec`` may be a parsed :class:`CronSpec` or an expression string.
    ``after`` must be a timezone-aware datetime; it is converted to UTC.
    Results have zero seconds and microseconds.  The search gives up after
    :data:`SEARCH_HORIZON_YEARS` years, so fewer than ``count`` results may be
    returned for a schedule that never fires (for example ``30 12 31 2 *``).

    Raises:
        CronParseError: if ``spec`` is an invalid expression.
        TypeError: if ``after`` is not a datetime.
        ValueError: if ``after`` is naive or ``count`` is not a positive int.
    """
    if isinstance(spec, str):
        spec = parse_cron(spec)
    if not isinstance(spec, CronSpec):
        raise TypeError("spec must be a CronSpec or an expression string")
    if not isinstance(after, datetime):
        raise TypeError("after must be a datetime")
    if after.tzinfo is None or after.utcoffset() is None:
        raise ValueError("after must be timezone-aware")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")

    start = after.astimezone(timezone.utc)
    # Smallest whole minute strictly greater than ``start``.
    first = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
    last_day = min(first.date() + timedelta(days=366 * SEARCH_HORIZON_YEARS), date.max)
    hours = sorted(spec.hours)
    minutes = sorted(spec.minutes)
    results: list[datetime] = []
    day = first.date()
    while day <= last_day and len(results) < count:
        if spec.matches_day(day):
            for hour in hours:
                for minute in minutes:
                    candidate = datetime.combine(
                        day, time(hour, minute), tzinfo=timezone.utc
                    )
                    if candidate < first:
                        continue
                    results.append(candidate)
                    if len(results) == count:
                        return results
        day += timedelta(days=1)
    return results
