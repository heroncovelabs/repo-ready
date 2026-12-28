"""Firing counts and overlaps of two 5-field cron schedules (variant d28d-087).

Interval is half-open [start, end) in UTC, minute resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

MAX_SPAN = timedelta(days=366)
_RANGES = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))


@dataclass(frozen=True)
class CronSchedule:
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]  # 0=Sunday
    dom_star: bool
    dow_star: bool


@dataclass(frozen=True)
class CronWindowReport:
    start: datetime
    end: datetime
    count_a: int
    count_b: int
    overlap_count: int
    overlaps: tuple[datetime, ...]
    windows: tuple[tuple[datetime, datetime], ...]  # consecutive overlap runs


def _parse_int(text: str, lo: int, hi: int) -> int:
    if not text.isdigit():
        raise ValueError(f"invalid cron value: {text!r}")
    value = int(text)
    if not lo <= value <= hi:
        raise ValueError(f"cron value {value} out of range {lo}-{hi}")
    return value


def _parse_field(field: str, lo: int, hi: int) -> tuple[frozenset[int], bool]:
    if not field:
        raise ValueError("empty cron field")
    values: set[int] = set()
    for part in field.split(","):
        base, sep, step_text = part.partition("/")
        step = 1
        if sep:
            step = _parse_int(step_text, 1, hi - lo + 1)
        if base == "*":
            first, last = lo, hi
        elif "-" in base:
            a, _, b = base.partition("-")
            first, last = _parse_int(a, lo, hi), _parse_int(b, lo, hi)
            if first > last:
                raise ValueError(f"descending range: {base!r}")
        else:
            first = _parse_int(base, lo, hi)
            last = hi if sep else first
        values.update(range(first, last + 1, step))
    return frozenset(values), field == "*"


def parse_cron(expr: str) -> CronSchedule:
    if not isinstance(expr, str):
        raise TypeError("cron expression must be a string")
    parts = expr.split()
    if len(parts) != 5:
        raise ValueError(f"cron expression must have 5 fields: {expr!r}")
    parsed = [_parse_field(p, lo, hi) for p, (lo, hi) in zip(parts, _RANGES)]
    weekdays = frozenset(v % 7 for v in parsed[4][0])
    return CronSchedule(
        parsed[0][0], parsed[1][0], parsed[2][0], parsed[3][0],
        weekdays, parsed[2][1], parsed[4][1],
    )


def _matches(s: CronSchedule, t: datetime) -> bool:
    if t.minute not in s.minutes or t.hour not in s.hours or t.month not in s.months:
        return False
    dom_ok = t.day in s.days
    dow_ok = (t.isoweekday() % 7) in s.weekdays
    if s.dom_star or s.dow_star:
        return dom_ok and dow_ok
    return dom_ok or dow_ok


def _check_bounds(start: datetime, end: datetime) -> None:
    for name, v in (("start", start), ("end", end)):
        if not isinstance(v, datetime):
            raise TypeError(f"{name} must be a datetime")
        if v.tzinfo is None or v.utcoffset() != timedelta(0):
            raise ValueError(f"{name} must be timezone-aware UTC")
    if end < start:
        raise ValueError("end must not be before start")
    if end - start > MAX_SPAN:
        raise ValueError("interval exceeds 366 days")


def firings(expr: str, start: datetime, end: datetime) -> list[datetime]:
    """Sorted firing times in [start, end)."""
    schedule = parse_cron(expr)
    _check_bounds(start, end)
    t = start.astimezone(timezone.utc).replace(second=0, microsecond=0)
    if t < start:
        t += timedelta(minutes=1)
    out: list[datetime] = []
    while t < end:
        if _matches(schedule, t):
            out.append(t)
        t += timedelta(minutes=1)
    return out


def compare_schedules(
    expr_a: str, expr_b: str, start: datetime, end: datetime
) -> CronWindowReport:
    a = firings(expr_a, start, end)
    b = firings(expr_b, start, end)
    common = sorted(set(a) & set(b))
    windows: list[tuple[datetime, datetime]] = []
    one = timedelta(minutes=1)
    for t in common:
        if windows and windows[-1][1] == t:
            windows[-1] = (windows[-1][0], t + one)
        else:
            windows.append((t, t + one))
    return CronWindowReport(
        start, end, len(a), len(b), len(common), tuple(common), tuple(windows)
    )
