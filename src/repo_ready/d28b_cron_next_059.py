"""Evaluate standard 5-field cron expressions into deterministic next-fire times.

Pure standard library.  An expression has five whitespace-separated fields::

    minute (0-59)  hour (0-23)  day-of-month (1-31)  month (1-12 or JAN-DEC)
    day-of-week (0-7 or SUN-SAT, where 0 and 7 are Sunday)

Each field accepts ``*``, a value, a range ``a-b``, a step ``*/n`` or ``a-b/n``
(``a/n`` means ``a`` through the field maximum), and comma-separated lists of
these.  Names are case-insensitive.  Following the classic cron rule, when
neither day field is a bare ``*`` a day matches if either field matches; when
one of them is ``*`` both must match.

All times are UTC.  :func:`next_fire` takes an aware datetime, and returns the
first whole minute strictly after it, as an aware UTC datetime.  Invalid
expressions raise :class:`CronExpressionError` (a ``ValueError``); arguments of
the wrong Python type raise ``TypeError``.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

__all__ = [
    "CronExpressionError",
    "CronSpec",
    "next_fire",
    "next_fires",
    "parse_cron",
]

# Search horizon in days.  Covers the longest gap of any satisfiable
# expression (e.g. Feb 29 falling on a given weekday recurs within 40 years).
MAX_SEARCH_DAYS = 366 * 40

_UTC = timezone.utc
_NUMBER = re.compile(r"[0-9]{1,3}")
_STEP = re.compile(r"[0-9]{1,3}")

_MONTH_NAMES = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN",
                "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_DOW_NAMES = ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT")


class CronExpressionError(ValueError):
    """Raised when a cron expression is malformed or out of range."""


@dataclass(frozen=True)
class CronSpec:
    """A parsed cron expression.  All value tuples are sorted and unique.

    ``days_of_week`` uses cron numbering (0 = Sunday .. 6 = Saturday).
    ``dom_star`` / ``dow_star`` record whether that day field began with ``*``.
    """

    source: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_star: bool
    dow_star: bool


def _value(text: str, lo: int, hi: int, names: tuple[str, ...] | None, label: str) -> int:
    if _NUMBER.fullmatch(text):
        number = int(text)
    elif names is not None and len(text) == 3 and text.upper() in names:
        number = names.index(text.upper()) + (1 if label == "month" else 0)
    else:
        raise CronExpressionError(f"invalid {label} value {text!r}")
    if not lo <= number <= hi:
        raise CronExpressionError(f"{label} value {number} outside {lo}-{hi}")
    return number


def _parse_field(
    text: str,
    lo: int,
    hi: int,
    label: str,
    names: tuple[str, ...] | None = None,
) -> tuple[set[int], bool]:
    values: set[int] = set()
    for item in text.split(","):
        parts = item.split("/")
        if len(parts) > 2:
            raise CronExpressionError(f"invalid {label} item {item!r}")
        base = parts[0]
        step = 1
        has_step = len(parts) == 2
        if has_step:
            if not _STEP.fullmatch(parts[1]) or int(parts[1]) < 1:
                raise CronExpressionError(f"invalid {label} step {parts[1]!r}")
            step = int(parts[1])
            if step > hi - lo + 1:
                raise CronExpressionError(f"{label} step {step} exceeds field range")

        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            bounds = base.split("-")
            if len(bounds) != 2:
                raise CronExpressionError(f"invalid {label} range {base!r}")
            start = _value(bounds[0], lo, hi, names, label)
            end = _value(bounds[1], lo, hi, names, label)
            if start > end:
                raise CronExpressionError(f"{label} range {base!r} runs backwards")
        else:
            start = _value(base, lo, hi, names, label)
            end = hi if has_step else start
        values.update(range(start, end + 1, step))
    return values, text.startswith("*")


def parse_cron(expression: str) -> CronSpec:
    """Parse a 5-field cron expression into a :class:`CronSpec`."""
    if not isinstance(expression, str):
        raise TypeError(f"expression must be str, not {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != 5:
        raise CronExpressionError(
            f"expected 5 fields, got {len(fields)} in {expression!r}"
        )
    minute, hour, dom, month, dow = fields
    minutes, _ = _parse_field(minute, 0, 59, "minute")
    hours, _ = _parse_field(hour, 0, 23, "hour")
    days, dom_star = _parse_field(dom, 1, 31, "day-of-month")
    months, _ = _parse_field(month, 1, 12, "month", _MONTH_NAMES)
    weekdays, dow_star = _parse_field(dow, 0, 7, "day-of-week", _DOW_NAMES)
    # 7 is an alias for Sunday (0).
    weekdays = {0 if d == 7 else d for d in weekdays}
    return CronSpec(
        source=expression.strip(),
        minutes=tuple(sorted(minutes)),
        hours=tuple(sorted(hours)),
        days_of_month=tuple(sorted(days)),
        months=tuple(sorted(months)),
        days_of_week=tuple(sorted(weekdays)),
        dom_star=dom_star,
        dow_star=dow_star,
    )


def _as_spec(expression: str | CronSpec) -> CronSpec:
    if isinstance(expression, CronSpec):
        return expression
    return parse_cron(expression)


def _check_after(after: datetime) -> datetime:
    if not isinstance(after, datetime):
        raise TypeError(f"after must be datetime, not {type(after).__name__}")
    if after.tzinfo is None or after.utcoffset() is None:
        raise ValueError("after must be a timezone-aware datetime")
    return after.astimezone(_UTC)


def _day_matches(spec: CronSpec, day: date) -> bool:
    dom_ok = day.day in spec.days_of_month
    cron_dow = (day.weekday() + 1) % 7
    dow_ok = cron_dow in spec.days_of_week
    if spec.dom_star or spec.dow_star:
        return dom_ok and dow_ok
    return dom_ok or dow_ok


def next_fire(expression: str | CronSpec, after: datetime) -> datetime:
    """Return the first UTC minute strictly after ``after`` that matches.

    ``after`` must be timezone-aware; seconds and microseconds are ignored
    for the purpose of the search.  Raises :class:`CronExpressionError` if the
    expression never fires within the search horizon, for example
    ``0 0 31 2 *``.
    """
    spec = _as_spec(expression)
    minute_of_day = sorted(h * 60 + m for h in spec.hours for m in spec.minutes)
    try:
        start = _check_after(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
        start_minute = start.hour * 60 + start.minute
        for offset in range(MAX_SEARCH_DAYS):
            day = start.date() + timedelta(days=offset)
            if day.month not in spec.months or not _day_matches(spec, day):
                continue
            first_minute = start_minute if offset == 0 else 0
            index = bisect_left(minute_of_day, first_minute)
            if index < len(minute_of_day):
                hhmm = minute_of_day[index]
                return datetime.combine(day, time(hhmm // 60, hhmm % 60), tzinfo=_UTC)
    except OverflowError as exc:
        raise CronExpressionError("next fire time is beyond the representable range") from exc
    raise CronExpressionError(f"expression {spec.source!r} never fires")


def next_fires(expression: str | CronSpec, after: datetime, count: int) -> tuple[datetime, ...]:
    """Return the next ``count`` fire times after ``after``, strictly increasing."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be int, not {type(count).__name__}")
    if count < 0:
        raise ValueError("count must be >= 0")
    spec = _as_spec(expression)
    results: list[datetime] = []
    cursor = after
    for _ in range(count):
        nxt = next_fire(spec, cursor)
        results.append(nxt)
        cursor = nxt
    return tuple(results)
