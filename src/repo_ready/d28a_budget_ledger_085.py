"""Per-task USD spend ledger with exact integer microdollar arithmetic.

Amounts are stored as integer microdollars (1 USD = 1_000_000 microdollars),
so sums are exact and never suffer floating-point drift.  Records carry a
task identifier, a calendar day (``YYYY-MM-DD``) and a non-negative amount.

The module provides:

* :func:`aggregate_task_totals` - total microdollars per task, sorted by task id.
* :func:`daily_rollup` - total microdollars and record count per day, sorted by day.
* :func:`find_cap_breaches` - flags tasks whose total exceeds a per-task cap and
  days whose total exceeds an optional daily cap.

Every public entry point validates its inputs and raises ``TypeError`` for
wrong types and ``ValueError`` for malformed values.  The module is pure: it
has no side effects, performs no I/O and uses only the standard library.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "MAX_MICRODOLLARS",
    "CapBreach",
    "DailyTotal",
    "SpendRecord",
    "aggregate_task_totals",
    "daily_rollup",
    "find_cap_breaches",
]

MICRODOLLARS_PER_USD = 1_000_000
MAX_MICRODOLLARS = 2**63 - 1
MAX_TASK_ID_LENGTH = 128

_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _check_task_id(task_id: object) -> str:
    if not isinstance(task_id, str):
        raise TypeError(f"task_id must be a str, got {type(task_id).__name__}")
    if not task_id or task_id != task_id.strip():
        raise ValueError("task_id must be non-empty with no leading or trailing whitespace")
    if len(task_id) > MAX_TASK_ID_LENGTH:
        raise ValueError(f"task_id must be at most {MAX_TASK_ID_LENGTH} characters")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in task_id):
        raise ValueError("task_id must not contain control characters")
    return task_id


def _check_day(day: object) -> str:
    if not isinstance(day, str):
        raise TypeError(f"day must be a str in YYYY-MM-DD form, got {type(day).__name__}")
    if not _DAY_RE.match(day):
        raise ValueError(f"day must be in YYYY-MM-DD form, got {day!r}")
    try:
        _dt.date.fromisoformat(day)
    except ValueError as exc:
        raise ValueError(f"day is not a valid calendar date: {day!r}") from exc
    return day


def _check_microdollars(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    if value > MAX_MICRODOLLARS:
        raise ValueError(f"{name} must be at most {MAX_MICRODOLLARS}, got {value}")
    return value


@dataclass(frozen=True)
class SpendRecord:
    """One spend event: ``microdollars`` spent by ``task_id`` on ``day``."""

    task_id: str
    day: str
    microdollars: int

    def __post_init__(self) -> None:
        _check_task_id(self.task_id)
        _check_day(self.day)
        _check_microdollars(self.microdollars, "microdollars")


@dataclass(frozen=True)
class DailyTotal:
    """Sum of all spend recorded on one ``day``."""

    day: str
    microdollars: int
    record_count: int

    def __post_init__(self) -> None:
        _check_day(self.day)
        _check_microdollars(self.microdollars, "microdollars")
        if isinstance(self.record_count, bool) or not isinstance(self.record_count, int):
            raise TypeError("record_count must be an int")
        if self.record_count < 1:
            raise ValueError("record_count must be at least 1")


@dataclass(frozen=True)
class CapBreach:
    """A cap that was exceeded.

    ``task_id`` is set for a per-task breach and ``None`` for a daily breach,
    in which case ``day`` is set.  ``excess`` is ``total - cap`` and is always
    positive.
    """

    kind: str
    key: str
    total: int
    cap: int
    excess: int


def _validated_records(records: Iterable[SpendRecord]) -> list[SpendRecord]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of SpendRecord")
    out: list[SpendRecord] = []
    for index, record in enumerate(records):
        if not isinstance(record, SpendRecord):
            raise TypeError(
                f"records[{index}] must be a SpendRecord, got {type(record).__name__}"
            )
        out.append(record)
    return out


def aggregate_task_totals(records: Iterable[SpendRecord]) -> tuple[tuple[str, int], ...]:
    """Return ``(task_id, total_microdollars)`` pairs sorted by task id.

    Empty input yields an empty tuple.
    """
    totals: dict[str, int] = {}
    for record in _validated_records(records):
        totals[record.task_id] = totals.get(record.task_id, 0) + record.microdollars
    return tuple(sorted(totals.items()))


def daily_rollup(records: Iterable[SpendRecord]) -> tuple[DailyTotal, ...]:
    """Return one :class:`DailyTotal` per day that has records, sorted by day."""
    sums: dict[str, int] = {}
    counts: dict[str, int] = {}
    for record in _validated_records(records):
        sums[record.day] = sums.get(record.day, 0) + record.microdollars
        counts[record.day] = counts.get(record.day, 0) + 1
    return tuple(
        DailyTotal(day=day, microdollars=sums[day], record_count=counts[day])
        for day in sorted(sums)
    )


def find_cap_breaches(
    records: Iterable[SpendRecord],
    task_caps: Mapping[str, int] | None = None,
    daily_cap: int | None = None,
) -> tuple[CapBreach, ...]:
    """Return every cap that is strictly exceeded.

    * ``task_caps`` maps task ids to per-task caps in microdollars.  A task
      whose total is greater than its cap yields a ``kind="task"`` breach.
      Tasks without a cap are not checked.
    * ``daily_cap`` applies to each day's total across all tasks and yields a
      ``kind="daily"`` breach with ``key`` set to the day.

    A total equal to the cap is not a breach.  Breaches are sorted by kind
    (``"daily"`` before ``"task"``) and then by key.
    """
    recs = _validated_records(records)
    caps: dict[str, int] = {}
    if task_caps is not None:
        if not isinstance(task_caps, Mapping):
            raise TypeError("task_caps must be a mapping of task_id to cap")
        for task_id, cap in task_caps.items():
            caps[_check_task_id(task_id)] = _check_microdollars(cap, f"task_caps[{task_id!r}]")
    if daily_cap is not None:
        daily_cap = _check_microdollars(daily_cap, "daily_cap")

    breaches: list[CapBreach] = []
    if daily_cap is not None:
        for row in daily_rollup(recs):
            if row.microdollars > daily_cap:
                breaches.append(
                    CapBreach("daily", row.day, row.microdollars, daily_cap,
                              row.microdollars - daily_cap)
                )
    for task_id, total in aggregate_task_totals(recs):
        cap = caps.get(task_id)
        if cap is not None and total > cap:
            breaches.append(CapBreach("task", task_id, total, cap, total - cap))
    breaches.sort(key=lambda b: (0 if b.kind == "daily" else 1, b.key))
    return tuple(breaches)
