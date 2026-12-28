"""Deterministic next-fire computation for standard 5-field cron expressions.

An expression has five whitespace-separated fields::

    minute(0-59) hour(0-23) day-of-month(1-31) month(1-12) day-of-week(0-7)

Each field accepts ``*``, single values, ``a-b`` ranges, ``*/n`` and ``a-b/n``
steps, and comma-separated lists of those.  Month names (``jan``..``dec``) and
weekday names (``sun``..``sat``) are accepted case-insensitively.  Day-of-week
``0`` and ``7`` both mean Sunday.

Day matching follows the classic cron rule: when both day-of-month and
day-of-week are restricted (neither starts with ``*``), a day matches if
either field matches; otherwise both must match.

All computation is in UTC.  Timezone-aware datetimes are converted to UTC;
naive datetimes are rejected rather than guessed at.  Only the standard
library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronExpression",
    "CronParseError",
    "cron_next",
    "cron_next_many",
    "parse_cron",
]

_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}
_DOW_NAMES = {name: index for index, name in enumerate(("sun", "mon", "tue", "wed", "thu", "fri", "sat"))}

# (name, low, high, names) for the five fields, in expression order.
_FIELD_SPECS: tuple[tuple[str, int, int, dict[str, int]], ...] = (
    ("minute", 0, 59, {}),
    ("hour", 0, 23, {}),
    ("day-of-month", 1, 31, {}),
    ("month", 1, 12, _MONTH_NAMES),
    ("day-of-week", 0, 7, _DOW_NAMES),
)

# Upper bound on day-level scanning. 400 Gregorian years is one full cycle,
# so any satisfiable expression is found within it.
_MAX_SCAN_DAYS = 146097 + 366
_MAX_MANY = 10000


class CronParseError(ValueError):
    """Raised for a malformed cron expression or an impossible schedule."""


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression.

    Each set holds the concrete values the field allows.  ``day_of_week``
    uses 0-6 with 0 = Sunday.  ``dom_restricted`` and ``dow_restricted``
    record whether the raw field was something other than a leading ``*``,
    which controls how day-of-month and day-of-week combine.
    """

    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool


def _is_digits(text: str) -> bool:
    return text.isascii() and text.isdigit()


def _parse_int(text: str, name: str, low: int, high: int, names: dict[str, int]) -> int:
    if not text:
        raise CronParseError(f"empty value in {name} field")
    if _is_digits(text):
        value = int(text)
    else:
        value = names.get(text.lower())
        if value is None:
            raise CronParseError(f"invalid {name} value: {text!r}")
    if not low <= value <= high:
        raise CronParseError(f"{name} value {value} out of range {low}-{high}")
    return value


def _parse_field(raw: str, name: str, low: int, high: int, names: dict[str, int]) -> frozenset[int]:
    if not raw:
        raise CronParseError(f"empty {name} field")
    values: set[int] = set()
    for part in raw.split(","):
        if not part:
            raise CronParseError(f"empty list item in {name} field")
        base, slash, step_text = part.partition("/")
        if slash:
            if not _is_digits(step_text) or int(step_text) < 1:
                raise CronParseError(f"invalid step {step_text!r} in {name} field")
            step = int(step_text)
        else:
            step = 1
        if base == "*":
            start, end = low, high
        elif "-" in base:
            left, dash, right = base.partition("-")
            if not dash or "-" in right:
                raise CronParseError(f"invalid range {base!r} in {name} field")
            start = _parse_int(left, name, low, high, names)
            end = _parse_int(right, name, low, high, names)
            if start > end:
                raise CronParseError(f"descending range {base!r} in {name} field")
        else:
            if slash:
                # "a/n" means a through the end of the field, stepping by n.
                start = _parse_int(base, name, low, high, names)
                end = high
            else:
                start = end = _parse_int(base, name, low, high, names)
        values.update(range(start, end + 1, step))
    return frozenset(values)


def parse_cron(expression: object) -> CronExpression:
    """Parse a 5-field cron expression into a :class:`CronExpression`.

    Raises :class:`CronParseError` for any malformed input, including non-string
    values, wrong field counts, out-of-range numbers and bad names.
    """
    if not isinstance(expression, str):
        raise CronParseError(f"cron expression must be str, not {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != 5:
        raise CronParseError(f"cron expression must have 5 fields, got {len(fields)}")
    parsed = []
    for raw, (name, low, high, names) in zip(fields, _FIELD_SPECS):
        values = _parse_field(raw, name, low, high, names)
        if name == "day-of-week":
            values = frozenset(0 if v == 7 else v for v in values)
        parsed.append(values)
    return CronExpression(
        minutes=parsed[0],
        hours=parsed[1],
        days_of_month=parsed[2],
        months=parsed[3],
        days_of_week=parsed[4],
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _day_matches(spec: CronExpression, day: datetime) -> bool:
    dom_ok = day.day in spec.days_of_month
    # Python: Monday=0..Sunday=6; cron: Sunday=0..Saturday=6.
    dow_ok = (day.weekday() + 1) % 7 in spec.days_of_week
    if spec.dom_restricted and spec.dow_restricted:
        return dom_ok or dow_ok
    return dom_ok and dow_ok


def _coerce_after(after: object) -> datetime:
    if not isinstance(after, datetime):
        raise TypeError(f"after must be datetime, not {type(after).__name__}")
    if after.tzinfo is None or after.utcoffset() is None:
        raise ValueError("after must be timezone-aware")
    return after.astimezone(timezone.utc)


def _coerce_spec(expression: object) -> CronExpression:
    if isinstance(expression, CronExpression):
        return expression
    return parse_cron(expression)


def cron_next(expression: object, after: object) -> datetime:
    """Return the first UTC fire time strictly after ``after``.

    Seconds and microseconds of the result are always zero.  ``expression`` may
    be a cron string or an already-parsed :class:`CronExpression`.  Raises
    :class:`CronParseError` for a bad expression or one that never fires, and
    ``TypeError``/``ValueError`` for a non-datetime or naive ``after``.
    """
    spec = _coerce_spec(expression)
    start = _coerce_after(after)
    t = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
    try:
        for _ in range(_MAX_SCAN_DAYS):
            if t.month not in spec.months:
                t = _next_month_start(t)
                continue
            if not _day_matches(spec, t):
                t = t.replace(hour=0, minute=0) + timedelta(days=1)
                continue
            if t.hour not in spec.hours:
                t = t.replace(minute=0) + timedelta(hours=1)
                continue
            if t.minute not in spec.minutes:
                t = t + timedelta(minutes=1)
                continue
            return t
    except (OverflowError, ValueError):
        raise CronParseError("no fire time before datetime.max") from None
    raise CronParseError("cron expression never fires")


def _next_month_start(t: datetime) -> datetime:
    if t.month == 12:
        return t.replace(year=t.year + 1, month=1, day=1, hour=0, minute=0)
    return t.replace(month=t.month + 1, day=1, hour=0, minute=0)


def cron_next_many(expression: object, after: object, count: object) -> tuple[datetime, ...]:
    """Return the next ``count`` fire times after ``after``, in ascending order.

    ``count`` must be an int (not bool) from 1 to 10000.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be int, not {type(count).__name__}")
    if not 1 <= count <= _MAX_MANY:
        raise ValueError(f"count must be between 1 and {_MAX_MANY}, got {count}")
    spec = _coerce_spec(expression)
    results: list[datetime] = []
    current = _coerce_after(after)
    for _ in range(count):
        nxt = cron_next(spec, current)
        results.append(nxt)
        current = nxt
    return tuple(results)
