"""Strict 5-field cron expression parser with deterministic next-N iteration.

A expression has five whitespace-separated fields in this order::

    minute (0-59)  hour (0-23)  day-of-month (1-31)  month (1-12 or JAN-DEC)
    day-of-week (0-6, SUN=0, or SUN-SAT; 7 is accepted as Sunday)

Each field accepts ``*``, single values, ``a-b`` ranges, ``*/n`` or ``a-b/n``
steps, and comma-separated lists of those.  Names are case-insensitive and
only valid in the month and day-of-week fields.

Day matching follows the standard cron union rule: when both the day-of-month
and day-of-week fields are restricted (not ``*``), a day matches if either one
matches; otherwise the restricted field alone decides.

All datetimes are treated as UTC.  Malformed input raises :class:`CronParseError`
carrying the field name, the offending text and a short reason.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

__all__ = [
    "CronParseError",
    "CronExpression",
    "parse_cron",
    "next_fire_times",
]

FIELD_NAMES = ("minute", "hour", "dom", "month", "dow")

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
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_DOW_NAMES = {
    name: index
    for index, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}
_NAMES = {"month": _MONTH_NAMES, "dow": _DOW_NAMES}

# Upper bound on the calendar search (about 8 years covers every leap-day
# schedule, including century years that skip a leap day).
_SEARCH_LIMIT_DAYS = 366 * 8


class CronParseError(ValueError):
    """Structured parse error for a cron expression.

    Attributes:
        field: the field name (``minute``, ``hour``, ``dom``, ``month``, ``dow``)
            or ``expression`` for whole-expression problems.
        text: the offending text.
        reason: a short human-readable reason.
    """

    def __init__(self, field: str, text: str, reason: str) -> None:
        self.field = field
        self.text = text
        self.reason = reason
        super().__init__(f"invalid {field} field {text!r}: {reason}")


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression.

    Each set holds the concrete allowed values.  ``dow`` is normalised to
    0-6 (Sunday=0); ``dom_restricted`` / ``dow_restricted`` record whether
    the source field was anything other than a bare ``*``.
    """

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    doms: frozenset[int]
    months: frozenset[int]
    dows: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches(self, moment: _dt.datetime) -> bool:
        """Return True when ``moment`` (UTC) satisfies every field."""
        if moment.minute not in self.minutes or moment.hour not in self.hours:
            return False
        if moment.month not in self.months:
            return False
        return self._day_matches(moment.date())

    def _day_matches(self, day: _dt.date) -> bool:
        dom_ok = day.day in self.doms
        # Python: Monday=0 .. Sunday=6; cron: Sunday=0 .. Saturday=6.
        dow_ok = (day.weekday() + 1) % 7 in self.dows
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        if self.dom_restricted:
            return dom_ok
        if self.dow_restricted:
            return dow_ok
        return True


def _parse_int(field: str, text: str, token: str) -> int:
    if not token.isdigit():
        raise CronParseError(field, text, f"'{token}' is not a number")
    return int(token)


def _parse_value(field: str, text: str, token: str) -> int:
    """Parse a single numeric or named value and check it against bounds."""
    names = _NAMES.get(field)
    if names is not None and token.upper() in names:
        return names[token.upper()]
    if not token:
        raise CronParseError(field, text, "empty value")
    value = _parse_int(field, text, token)
    low, high = _BOUNDS[field]
    if not low <= value <= high:
        raise CronParseError(
            field, text, f"value {value} out of range {low}-{high}"
        )
    return value


def _parse_part(field: str, text: str, part: str) -> set[int]:
    """Parse one comma-list element: ``*``, value, range, with optional step."""
    if not part:
        raise CronParseError(field, text, "empty list element")
    base, slash, step_text = part.partition("/")
    low, high = _BOUNDS[field]

    step = 1
    if slash:
        if not step_text:
            raise CronParseError(field, text, "missing step after '/'")
        step = _parse_int(field, text, step_text)
        if step == 0:
            raise CronParseError(field, text, "step must be at least 1")

    if base == "*":
        start, end = low, high
    elif "-" in base:
        left, dash, right = base.partition("-")
        if not dash or not left or not right or "-" in right:
            raise CronParseError(field, text, f"malformed range '{base}'")
        start = _parse_value(field, text, left)
        end = _parse_value(field, text, right)
        if start > end:
            raise CronParseError(
                field, text, f"range {start}-{end} runs backwards"
            )
    else:
        start = _parse_value(field, text, base)
        # A bare value with a step (e.g. 5/15) runs from that value to the top.
        end = high if slash else start

    if slash and step > high - low + 1:
        raise CronParseError(field, text, f"step {step} exceeds field size")
    return set(range(start, end + 1, step))


def _parse_field(field: str, text: str) -> set[int]:
    if not text:
        raise CronParseError(field, text, "field is empty")
    values: set[int] = set()
    for part in text.split(","):
        values |= _parse_part(field, text, part)
    return values


def _normalise_dow(values: set[int]) -> frozenset[int]:
    # 7 is an alias for Sunday (0).
    return frozenset(0 if value == 7 else value for value in values)


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression.

    Raises:
        TypeError: if ``expression`` is not a string.
        CronParseError: for a wrong field count or any malformed field.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a str")
    fields = expression.split()
    if len(fields) != 5:
        raise CronParseError(
            "expression",
            expression,
            f"expected 5 fields, found {len(fields)}",
        )
    texts = dict(zip(FIELD_NAMES, fields))
    minutes = _parse_field("minute", texts["minute"])
    hours = _parse_field("hour", texts["hour"])
    doms = _parse_field("dom", texts["dom"])
    months = _parse_field("month", texts["month"])
    dows = _normalise_dow(_parse_field("dow", texts["dow"]))
    return CronExpression(
        source=" ".join(fields),
        minutes=frozenset(minutes),
        hours=frozenset(hours),
        doms=frozenset(doms),
        months=frozenset(months),
        dows=dows,
        dom_restricted=texts["dom"] != "*",
        dow_restricted=texts["dow"] != "*",
    )


def _next_matching_day(expr: CronExpression, day: _dt.date, limit: _dt.date) -> _dt.date | None:
    """Return the first day >= ``day`` (and <= ``limit``) that matches, else None."""
    current = day
    while current <= limit:
        if current.month not in expr.months:
            # Jump to the first day of the next month.
            year = current.year + (current.month // 12)
            month = current.month % 12 + 1
            current = _dt.date(year, month, 1)
            continue
        if expr._day_matches(current):
            return current
        current += _dt.timedelta(days=1)
    return None


def next_fire_times(
    expression: str | CronExpression,
    start: _dt.datetime,
    count: int,
) -> list[_dt.datetime]:
    """Return the next ``count`` UTC fire times strictly after ``start``.

    ``start`` must be timezone-aware UTC or naive (treated as UTC); seconds and
    microseconds are discarded so the first candidate is the next whole minute
    after ``start``.  Results are returned in ascending order.  A count of 0
    returns an empty list.

    Raises:
        TypeError: for wrongly typed arguments (``count`` must be an int, not bool).
        ValueError: if ``count`` is negative or ``start`` has a non-UTC offset.
        CronParseError: if ``expression`` is a malformed string.
        RuntimeError: if the expression can never fire (e.g. Feb 30).
    """
    expr = parse_cron(expression) if isinstance(expression, str) else expression
    if not isinstance(expr, CronExpression):
        raise TypeError("expression must be a str or CronExpression")
    if not isinstance(start, _dt.datetime):
        raise TypeError("start must be a datetime")
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an int")
    if count < 0:
        raise ValueError("count must not be negative")
    if start.tzinfo is not None and start.utcoffset() != _dt.timedelta(0):
        raise ValueError("start must be in UTC")

    base = start.replace(tzinfo=None, second=0, microsecond=0)
    candidate = base + _dt.timedelta(minutes=1)
    results: list[_dt.datetime] = []
    while len(results) < count:
        found = _advance(expr, candidate)
        # Fire times are returned as timezone-aware UTC datetimes.
        results.append(found.replace(tzinfo=_dt.timezone.utc))
        candidate = found + _dt.timedelta(minutes=1)
    return results


def _advance(expr: CronExpression, candidate: _dt.datetime) -> _dt.datetime:
    """Return the first matching minute at or after ``candidate``."""
    limit = candidate.date() + _dt.timedelta(days=_SEARCH_LIMIT_DAYS)
    day = candidate.date()
    first_day = True
    while True:
        matched_day = _next_matching_day(expr, day, limit)
        if matched_day is None:
            raise RuntimeError(
                f"expression {expr.source!r} never fires within the search window"
            )
        if matched_day == candidate.date() and first_day:
            floor_time = candidate.time()
        else:
            floor_time = _dt.time(0, 0)
        first_day = False
        for hour in sorted(expr.hours):
            for minute in sorted(expr.minutes):
                moment = _dt.time(hour, minute)
                if moment >= floor_time:
                    return _dt.datetime.combine(matched_day, moment)
        day = matched_day + _dt.timedelta(days=1)
        if day > limit:
            raise RuntimeError(
                f"expression {expr.source!r} never fires within the search window"
            )
