"""Strict 5-field cron expression parser with deterministic next-N iteration.

Fields, in order: minute (0-59), hour (0-23), day-of-month (1-31),
month (1-12, or JAN..DEC) and day-of-week (0-7, where 0 and 7 are Sunday,
or SUN..SAT).  Each field accepts ``*``, single values, ``a-b`` ranges,
``*/n`` or ``a-b/n`` steps and comma-separated lists of those.

All times are naive-free UTC: datetimes passed in must be timezone-aware
with a zero UTC offset, or naive (treated as UTC).  Results are always
timezone-aware UTC datetimes.

Day matching follows the classic cron rule: when both day-of-month and
day-of-week are restricted (not ``*``), a day matches if EITHER field
matches; otherwise both must match.

Errors are reported as :class:`CronParseError` (a ``ValueError`` subclass)
carrying the offending ``field`` name and ``reason``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronParseError",
    "CronExpression",
    "parse_cron",
    "next_fire_times",
]

FIELD_NAMES = ("minute", "hour", "dom", "month", "dow")

_BOUNDS: dict[str, tuple[int, int]] = {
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

# Longest search horizon for next_fire_times: 400 years covers every
# Gregorian leap-cycle, so a valid expression always finds its next match.
_SEARCH_LIMIT_DAYS = 366 * 400


class CronParseError(ValueError):
    """Raised for malformed cron syntax; carries the field and a reason."""

    def __init__(self, field: str, reason: str, text: str = "") -> None:
        self.field = field
        self.reason = reason
        self.text = text
        detail = f"invalid {field} field" + (f" {text!r}" if text else "")
        super().__init__(f"{detail}: {reason}")


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression.

    Each attribute is a sorted tuple of the allowed integer values.
    ``dom_restricted`` / ``dow_restricted`` record whether the field was
    anything other than a bare ``*`` (used for the dom/dow union rule).
    Sunday is normalised to 0 in ``dow``.
    """

    minute: tuple[int, ...]
    hour: tuple[int, ...]
    dom: tuple[int, ...]
    month: tuple[int, ...]
    dow: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool

    def matches(self, moment: datetime) -> bool:
        """Return True when the UTC minute of ``moment`` satisfies every field."""
        moment = _as_utc(moment)
        if moment.second or moment.microsecond:
            return False
        if moment.minute not in self.minute or moment.hour not in self.hour:
            return False
        if moment.month not in self.month:
            return False
        return self._day_matches(moment)

    def _day_matches(self, moment: datetime) -> bool:
        dom_ok = moment.day in self.dom
        # Python: Monday=0 .. Sunday=6; cron: Sunday=0 .. Saturday=6.
        dow_ok = (moment.weekday() + 1) % 7 in self.dow
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


def _as_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError("moment must be a datetime")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    offset = moment.utcoffset()
    if offset is None or offset != timedelta(0):
        raise ValueError("datetime must be UTC (zero offset) or naive")
    return moment.astimezone(timezone.utc)


def _parse_value(field: str, token: str) -> int:
    """Parse one atom (number or name) for ``field``, range-checked."""
    low, high = _BOUNDS[field]
    names = _NAMES.get(field, {})
    upper = token.upper()
    if upper in names:
        return names[upper]
    if not token.isdigit():
        raise CronParseError(field, "expected a number or name", token)
    value = int(token)
    if not low <= value <= high:
        raise CronParseError(field, f"value {value} outside {low}-{high}", token)
    return value


def _expand_part(field: str, part: str) -> set[int]:
    """Expand one comma-list element (``*``, value, range, with optional step)."""
    if not part:
        raise CronParseError(field, "empty list element")
    low, high = _BOUNDS[field]
    base, slash, step_text = part.partition("/")
    step = 1
    if slash:
        if not step_text.isdigit():
            raise CronParseError(field, "step must be a positive integer", part)
        step = int(step_text)
        if step == 0:
            raise CronParseError(field, "step must be greater than zero", part)

    if base == "*":
        first, last = low, high
        if field == "dow":
            last = 6
    elif "-" in base:
        left, _, right = base.partition("-")
        if not left or not right or "-" in right:
            raise CronParseError(field, "malformed range", part)
        first = _parse_value(field, left)
        last = _parse_value(field, right)
        if first > last:
            raise CronParseError(field, "range start after end", part)
    else:
        first = _parse_value(field, base)
        last = high if slash else first
    values = set(range(first, last + 1, step))
    if field == "dow" and 7 in values:
        values.discard(7)
        values.add(0)
    return values


def _parse_field(field: str, text: str) -> tuple[set[int], bool]:
    """Return ``(values, restricted)`` for one whole field."""
    if not text:
        raise CronParseError(field, "field is empty")
    if text == "*":
        low, high = _BOUNDS[field]
        values = set(range(low, high + 1))
        if field == "dow":
            values.discard(7)
        return values, False
    values: set[int] = set()
    for part in text.split(","):
        values |= _expand_part(field, part)
    return values, True


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression into a :class:`CronExpression`.

    Raises:
        TypeError: if ``expression`` is not a string.
        CronParseError: on a wrong field count, empty field, out-of-range
            value, zero step, reversed range or malformed token.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    parts = expression.split()
    if len(parts) != 5:
        raise CronParseError(
            "expression", f"expected 5 fields, got {len(parts)}", expression
        )
    parsed: dict[str, tuple[set[int], bool]] = {}
    for name, text in zip(FIELD_NAMES, parts):
        parsed[name] = _parse_field(name, text)
    return CronExpression(
        minute=tuple(sorted(parsed["minute"][0])),
        hour=tuple(sorted(parsed["hour"][0])),
        dom=tuple(sorted(parsed["dom"][0])),
        month=tuple(sorted(parsed["month"][0])),
        dow=tuple(sorted(parsed["dow"][0])),
        dom_restricted=parsed["dom"][1],
        dow_restricted=parsed["dow"][1],
    )


def next_fire_times(
    expression: CronExpression | str, start: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` UTC fire times strictly after ``start``.

    ``start`` is truncated to the minute before searching, so a time that
    exactly matches is not returned for itself.  Results are ascending,
    timezone-aware UTC datetimes.

    Raises:
        TypeError: wrong types for ``expression``, ``start`` or ``count``.
        ValueError: ``count`` is negative.
    """
    if isinstance(expression, str):
        expression = parse_cron(expression)
    if not isinstance(expression, CronExpression):
        raise TypeError("expression must be a CronExpression or string")
    if not isinstance(count, int) or isinstance(count, bool):
        raise TypeError("count must be an int")
    if count < 0:
        raise ValueError("count must be non-negative")
    current = _as_utc(start).replace(second=0, microsecond=0)
    results: list[datetime] = []
    limit = current + timedelta(days=_SEARCH_LIMIT_DAYS)
    while len(results) < count:
        current += timedelta(minutes=1)
        if current > limit:
            raise ValueError("no matching fire time within search horizon")
        if expression.matches(current):
            results.append(current)
    return results
