"""Strict 5-field cron parser with deterministic next-N fire-time iteration.

A cron expression has five whitespace-separated fields: minute (0-59), hour
(0-23), day-of-month (1-31), month (1-12, or JAN-DEC) and day-of-week (0-6,
where 0 and 7 are Sunday, or SUN-SAT).  Each field accepts ``*``, single
values, ranges ``a-b``, steps ``*/n`` or ``a-b/n`` / ``a/n`` and comma lists.

Day matching follows the standard cron union rule: when both the day-of-month
and day-of-week fields are restricted (not ``*``), a day matches if either
field matches; otherwise the restricted field alone decides.

All times are naive-free UTC datetimes; iteration is pure and deterministic.

Errors are reported as :class:`CronParseError`, a ``ValueError`` subclass
carrying the field name and the offending text.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronExpression",
    "CronParseError",
    "parse_cron",
    "next_fire_times",
]

FIELD_NAMES = ("minute", "hour", "dom", "month", "dow")

# (low, high) inclusive bounds per field, before dow normalisation.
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
        ("jan", "feb", "mar", "apr", "may", "jun",
         "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}
_DOW_NAMES = {
    name: index
    for index, name in enumerate(("sun", "mon", "tue", "wed", "thu", "fri", "sat"))
}

_NAMED = {"month": _MONTH_NAMES, "dow": _DOW_NAMES}

# Hard cap on the search horizon: a valid expression fires at least once
# within 8 years (covers Feb 29 with dow constraints), so anything beyond
# this is treated as unsatisfiable.
_SEARCH_YEARS = 8


class CronParseError(ValueError):
    """Structured error raised for malformed cron expressions.

    Attributes:
        field: name of the field that failed (``minute`` ... ``dow``), or
            ``"expression"`` when the whole expression has the wrong shape.
        text: the offending text.
        reason: human-readable explanation.
    """

    def __init__(self, field: str, text: str, reason: str) -> None:
        self.field = field
        self.text = text
        self.reason = reason
        super().__init__(f"invalid {field} field {text!r}: {reason}")


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression.

    Each attribute is a frozenset of allowed integer values.  ``dom`` and
    ``dow`` also keep a flag telling whether the field was ``*`` (unrestricted),
    which the union day-matching rule needs.  ``dow`` values are normalised to
    0-6 (7 becomes 0).
    """

    source: str
    minute: frozenset[int]
    hour: frozenset[int]
    dom: frozenset[int]
    month: frozenset[int]
    dow: frozenset[int]
    dom_star: bool
    dow_star: bool

    def matches(self, moment: datetime) -> bool:
        """Return True when ``moment`` (UTC) satisfies every field."""
        if moment.minute not in self.minute or moment.hour not in self.hour:
            return False
        if moment.month not in self.month:
            return False
        return self._day_matches(moment)

    def _day_matches(self, moment: datetime) -> bool:
        dom_ok = moment.day in self.dom
        # Python weekday(): Monday=0 ... Sunday=6; cron: Sunday=0.
        dow_ok = (moment.weekday() + 1) % 7 in self.dow
        if not self.dom_star and not self.dow_star:
            return dom_ok or dow_ok
        if not self.dom_star:
            return dom_ok
        if not self.dow_star:
            return dow_ok
        return True


def _parse_value(field: str, token: str, text: str) -> int:
    """Parse one numeric or named value of ``field``."""
    low, high = _BOUNDS[field]
    names = _NAMED.get(field)
    if token.isdigit():
        value = int(token)
    elif names is not None and token.lower() in names:
        value = names[token.lower()]
    else:
        raise CronParseError(field, text, f"unknown value {token!r}")
    if not low <= value <= high:
        raise CronParseError(
            field, text, f"value {value} outside {low}-{high}"
        )
    return value


def _parse_part(field: str, part: str, text: str) -> set[int]:
    """Parse one comma-separated element: ``*``, value, range, with optional step."""
    if not part:
        raise CronParseError(field, text, "empty list element")
    base, slash, step_text = part.partition("/")
    if slash:
        if not step_text.isdigit():
            raise CronParseError(field, text, f"invalid step {step_text!r}")
        step = int(step_text)
        if step == 0:
            raise CronParseError(field, text, "step must be at least 1")
    else:
        step = 1

    low, high = _BOUNDS[field]
    if base == "*":
        start, end = low, high
    elif "-" in base:
        left, dash, right = base.partition("-")
        if not dash or not left or not right or "-" in right:
            raise CronParseError(field, text, f"malformed range {base!r}")
        start = _parse_value(field, left, text)
        end = _parse_value(field, right, text)
        if start > end:
            raise CronParseError(
                field, text, f"range {base!r} is reversed"
            )
    else:
        start = _parse_value(field, base, text)
        # "a/n" means from a up to the field maximum, stepping by n.
        end = high if slash else start

    if field == "dow" and end == 7 and base != "*":
        # Sunday may be written as 7; expand before stepping.
        values = set(range(start, end + 1, step))
        return {0 if value == 7 else value for value in values}
    return set(range(start, end + 1, step))


def _parse_field(field: str, text: str) -> frozenset[int]:
    """Parse one field's text into its set of allowed values."""
    if not text:
        raise CronParseError(field, text, "field is empty")
    values: set[int] = set()
    for part in text.split(","):
        values |= _parse_part(field, part, text)
    if field == "dow":
        values = {0 if value == 7 else value for value in values}
    return frozenset(values)


def parse_cron(expression: str) -> CronExpression:
    """Parse a five-field cron expression.

    Raises:
        TypeError: if ``expression`` is not a string.
        CronParseError: if the expression does not have exactly five fields
            or any field is malformed, out of range, or has a zero step.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    fields = expression.split()
    if len(fields) != 5:
        raise CronParseError(
            "expression",
            expression,
            f"expected 5 fields, found {len(fields)}",
        )
    parsed = {
        name: _parse_field(name, text) for name, text in zip(FIELD_NAMES, fields)
    }
    return CronExpression(
        source=expression,
        minute=parsed["minute"],
        hour=parsed["hour"],
        dom=parsed["dom"],
        month=parsed["month"],
        dow=parsed["dow"],
        dom_star=fields[2] == "*",
        dow_star=fields[4] == "*",
    )


def _as_utc_minute(start: datetime) -> datetime:
    """Validate ``start`` as an aware UTC datetime and truncate to the minute."""
    if not isinstance(start, datetime):
        raise TypeError("start must be a datetime")
    if start.tzinfo is None or start.utcoffset() != timedelta(0):
        raise ValueError("start must be a timezone-aware UTC datetime")
    return start.replace(second=0, microsecond=0, tzinfo=timezone.utc)


def next_fire_times(
    expression: "CronExpression | str", start: datetime, count: int
) -> list[datetime]:
    """Return up to ``count`` UTC fire times strictly after ``start``.

    ``start`` must be an aware datetime whose offset is UTC; seconds and
    microseconds are ignored, so a fire time equal to the start minute is not
    returned.  Results are ascending and deterministic.  The search gives up
    after eight years from ``start``; fewer results are returned if the
    expression cannot fire that often (for example ``0 0 31 2 *``).

    Raises:
        TypeError: if ``count`` is not an int or ``start`` is not a datetime.
        ValueError: if ``count`` is negative or ``start`` is not UTC-aware.
        CronParseError: if ``expression`` is a string that does not parse.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an int")
    if count < 0:
        raise ValueError("count must not be negative")
    cron = parse_cron(expression) if isinstance(expression, str) else expression
    if not isinstance(cron, CronExpression):
        raise TypeError("expression must be a string or CronExpression")
    moment = _as_utc_minute(start) + timedelta(minutes=1)
    # A timedelta rather than replace(year=...): Feb 29 + N years is invalid.
    horizon = moment + timedelta(days=366 * _SEARCH_YEARS)

    results: list[datetime] = []
    while len(results) < count and moment < horizon:
        # Skip whole units that cannot match, largest first, so the loop
        # never walks minute by minute through months that do not fit.
        if moment.month not in cron.month:
            moment = _next_month_start(moment)
            continue
        if not cron._day_matches(moment):
            moment = _next_day_start(moment)
            continue
        if moment.hour not in cron.hour:
            moment = _next_hour_start(moment)
            continue
        if moment.minute not in cron.minute:
            moment = moment + timedelta(minutes=1)
            continue
        results.append(moment)
        moment = moment + timedelta(minutes=1)
    return results


def _next_month_start(moment: datetime) -> datetime:
    """Return midnight on the first day of the month after ``moment``."""
    if moment.month == 12:
        return moment.replace(year=moment.year + 1, month=1, day=1, hour=0, minute=0)
    return moment.replace(month=moment.month + 1, day=1, hour=0, minute=0)


def _next_day_start(moment: datetime) -> datetime:
    """Return midnight of the day after ``moment``."""
    return (moment + timedelta(days=1)).replace(hour=0, minute=0)


def _next_hour_start(moment: datetime) -> datetime:
    """Return the top of the hour after ``moment``."""
    return (moment + timedelta(hours=1)).replace(minute=0)
