"""Strict 5-field cron parser with deterministic next-N fire-time iteration.

Pure standard library.  An expression has five whitespace-separated fields in
this order: minute (0-59), hour (0-23), day of month (1-31), month (1-12 or
``jan``-``dec``) and day of week (0-7 or ``sun``-``sat``; both 0 and 7 mean
Sunday).

Each field is a comma-separated list of items.  An item is one of:

- ``*`` (the full range),
- ``n`` (a single value),
- ``a-b`` (an inclusive range, ``a <= b``),
- any of the above followed by ``/step`` (``step >= 1``); ``*/s`` and ``a-b/s``
  step through the range, ``n/s`` steps from ``n`` to the field maximum.

Day-of-month and day-of-week use standard union semantics: when both fields
are restricted (neither starts with ``*``) a day matches if either matches;
when one starts with ``*`` only the other one decides.

All datetimes are UTC.  Timezone-aware datetimes are converted to UTC and
treated as such; naive datetimes are taken to already be UTC.  Results are
naive UTC datetimes truncated to the minute.  Iteration is strictly after the
given start instant.

Malformed input raises :class:`CronParseError`, a ``ValueError`` subclass that
carries the field name, the offending token and a reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronParseError",
    "CronSchedule",
    "parse_cron",
    "next_fire_times",
]

#: Maximum number of days searched before declaring an expression unsatisfiable.
SEARCH_HORIZON_DAYS = 400 * 366

_MONTH_NAMES = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_DOW_NAMES = {"sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6}


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    lo: int
    hi: int
    star_hi: int
    names: dict[str, int] | None = None


_FIELDS = (
    _FieldSpec("minute", 0, 59, 59),
    _FieldSpec("hour", 0, 23, 23),
    _FieldSpec("dom", 1, 31, 31),
    _FieldSpec("month", 1, 12, 12, _MONTH_NAMES),
    _FieldSpec("dow", 0, 7, 6, _DOW_NAMES),
)


class CronParseError(ValueError):
    """Structured error for a malformed cron expression.

    Attributes:
        field: the field name (``minute`` ... ``dow``), or ``None`` for
            expression-level problems such as the wrong number of fields.
        token: the offending text.
        reason: a human-readable explanation.
    """

    def __init__(self, field: str | None, token: str, reason: str) -> None:
        self.field = field
        self.token = token
        self.reason = reason
        where = f"field '{field}'" if field else "expression"
        super().__init__(f"{where} token {token!r}: {reason}")


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression: the allowed values of each field."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    doms: frozenset[int]
    months: frozenset[int]
    dows: frozenset[int]
    dom_star: bool
    dow_star: bool

    def day_matches(self, day: datetime) -> bool:
        """Return True when the calendar date of ``day`` is allowed."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.doms
        cron_dow = (day.weekday() + 1) % 7
        dow_ok = cron_dow in self.dows
        if self.dom_star and self.dow_star:
            return dom_ok and dow_ok
        if self.dom_star:
            return dow_ok
        if self.dow_star:
            return dom_ok
        return dom_ok or dow_ok


def _numeric(token: str, spec: _FieldSpec, whole: str) -> int:
    if token.isascii() and token.isdigit():
        value = int(token)
    elif spec.names is not None and token.lower() in spec.names:
        value = spec.names[token.lower()]
    else:
        raise CronParseError(spec.name, token, f"not a number or known name in {whole!r}")
    if not spec.lo <= value <= spec.hi:
        raise CronParseError(
            spec.name, token, f"value {value} outside {spec.lo}-{spec.hi}"
        )
    return value


def _parse_item(item: str, spec: _FieldSpec) -> set[int]:
    if item == "":
        raise CronParseError(spec.name, item, "empty list item")
    base, sep, step_tok = item.partition("/")
    step = 1
    if sep:
        if not (step_tok.isascii() and step_tok.isdigit()):
            raise CronParseError(spec.name, item, "malformed step")
        step = int(step_tok)
        if step == 0:
            raise CronParseError(spec.name, item, "step must be at least 1, got zero step")
    if base == "*":
        start, end = spec.lo, spec.star_hi
    elif "-" in base:
        parts = base.split("-")
        if len(parts) != 2:
            raise CronParseError(spec.name, item, "malformed range")
        start = _numeric(parts[0], spec, item)
        end = _numeric(parts[1], spec, item)
        if start > end:
            raise CronParseError(spec.name, item, f"range start {start} is after end {end}")
    else:
        start = _numeric(base, spec, item)
        end = spec.star_hi if sep else start
    values = set()
    for value in range(start, end + 1, step):
        values.add(0 if spec.name == "dow" and value == 7 else value)
    return values


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression, raising :class:`CronParseError` if invalid."""
    if not isinstance(expression, str):
        raise CronParseError(None, repr(expression), "expression must be a string")
    fields = expression.split()
    if len(fields) != 5:
        raise CronParseError(
            None, expression, f"expected 5 fields, found {len(fields)}"
        )
    parsed: list[frozenset[int]] = []
    star_flags: list[bool] = []
    for text, spec in zip(fields, _FIELDS):
        values: set[int] = set()
        for item in text.split(","):
            values |= _parse_item(item, spec)
        parsed.append(frozenset(values))
        star_flags.append(text.startswith("*"))
    return CronSchedule(
        expression=expression,
        minutes=parsed[0],
        hours=parsed[1],
        doms=parsed[2],
        months=parsed[3],
        dows=parsed[4],
        dom_star=star_flags[2],
        dow_star=star_flags[4],
    )


def _to_naive_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError(f"expected datetime, got {type(moment).__name__}")
    if moment.tzinfo is not None:
        moment = moment.astimezone(timezone.utc).replace(tzinfo=None)
    return moment.replace(second=0, microsecond=0)


def next_match(schedule: CronSchedule, moment: datetime) -> datetime | None:
    """Earliest minute >= ``moment`` (naive UTC) matching ``schedule``.

    Returns ``None`` when nothing matches within :data:`SEARCH_HORIZON_DAYS`.
    """
    limit = moment + timedelta(days=SEARCH_HORIZON_DAYS)
    cur = moment
    while cur <= limit:
        if cur.month not in schedule.months:
            cur = _first_of_next_month(cur)
            continue
        if not schedule.day_matches(cur):
            cur = cur.replace(hour=0, minute=0) + timedelta(days=1)
            continue
        if cur.hour not in schedule.hours:
            cur = cur.replace(minute=0) + timedelta(hours=1)
            continue
        if cur.minute not in schedule.minutes:
            cur = cur + timedelta(minutes=1)
            continue
        return cur
    return None


def _first_of_next_month(moment: datetime) -> datetime:
    if moment.month == 12:
        return moment.replace(year=moment.year + 1, month=1, day=1, hour=0, minute=0)
    return moment.replace(month=moment.month + 1, day=1, hour=0, minute=0)


def next_fire_times(
    expression: str | CronSchedule, start: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` fire times strictly after ``start`` (UTC).

    ``expression`` may be a cron string or an already parsed
    :class:`CronSchedule`.  ``count`` must be a non-negative integer.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be an int, got {type(count).__name__}")
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    schedule = expression if isinstance(expression, CronSchedule) else parse_cron(expression)
    cur = _to_naive_utc(start) + timedelta(minutes=1)
    results: list[datetime] = []
    while len(results) < count:
        found = next_match(schedule, cur)
        if found is None:
            raise CronParseError(
                None, schedule.expression, "expression never fires within search horizon"
            )
        results.append(found)
        cur = found + timedelta(minutes=1)
    return results
