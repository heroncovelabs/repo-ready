"""Per-task USD spend ledger with exact integer microdollar arithmetic.

Amounts are integers counted in microdollars (1 USD = 1_000_000 microdollars),
so sums are exact and never suffer floating-point drift.  Records carry a task
identifier, an ISO calendar day (``YYYY-MM-DD``) and a non-negative amount.

Public API:

* :func:`parse_record` validates a mapping and returns a :class:`SpendRecord`.
* :func:`aggregate_by_task` sums spend per task.
* :func:`daily_rollups` sums spend per day, with a per-task breakdown.
* :func:`cap_breaches` flags tasks whose total spend exceeds their cap.
* :func:`daily_cap_breaches` flags (day, task) pairs over a per-day cap.

All outputs are tuples sorted deterministically (by task id, then by day).
Inputs are never mutated and no I/O or global state is involved.  Only the
standard library is used.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MICRODOLLARS_PER_USD",
    "BudgetLedgerError",
    "SpendRecord",
    "TaskSpend",
    "DailyRollup",
    "CapBreach",
    "parse_record",
    "parse_records",
    "aggregate_by_task",
    "daily_rollups",
    "cap_breaches",
    "daily_cap_breaches",
    "format_microdollars",
]

MICRODOLLARS_PER_USD = 1_000_000


class BudgetLedgerError(ValueError):
    """Raised for malformed records, caps or other invalid ledger input."""


@dataclass(frozen=True)
class SpendRecord:
    """A single spend event for one task on one calendar day."""

    task_id: str
    day: str  # ISO date, YYYY-MM-DD
    amount_microdollars: int

    def __post_init__(self) -> None:
        _check_task_id(self.task_id)
        _check_day(self.day)
        _check_amount(self.amount_microdollars)


@dataclass(frozen=True)
class TaskSpend:
    """Total spend for one task across all of its records."""

    task_id: str
    total_microdollars: int


@dataclass(frozen=True)
class DailyRollup:
    """Total spend for one calendar day, with a per-task breakdown."""

    day: str
    total_microdollars: int
    by_task: tuple[TaskSpend, ...] = field(default=())


@dataclass(frozen=True)
class CapBreach:
    """A cap that was exceeded.

    ``day`` is ``None`` for a lifetime (all records) breach and the ISO day for
    a daily breach.  ``over_microdollars`` is ``spent - cap`` and is always > 0.
    """

    task_id: str
    day: str | None
    spent_microdollars: int
    cap_microdollars: int
    over_microdollars: int


def _check_task_id(value: object) -> None:
    if not isinstance(value, str):
        raise BudgetLedgerError(
            f"task_id must be a str, got {type(value).__name__}"
        )
    if not value.strip():
        raise BudgetLedgerError("task_id must be a non-empty string")
    if value != value.strip():
        raise BudgetLedgerError(
            f"task_id must not have leading or trailing whitespace: {value!r}"
        )


def _check_day(value: object) -> None:
    if not isinstance(value, str):
        raise BudgetLedgerError(
            f"day must be a str in YYYY-MM-DD form, got {type(value).__name__}"
        )
    if len(value) != 10 or value[4] != "-" or value[7] != "-":
        raise BudgetLedgerError(f"day must be in YYYY-MM-DD form: {value!r}")
    try:
        _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise BudgetLedgerError(f"invalid calendar day {value!r}: {exc}") from None


def _check_amount(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BudgetLedgerError(
            "amount_microdollars must be an int, got "
            f"{type(value).__name__}"
        )
    if value < 0:
        raise BudgetLedgerError(
            f"amount_microdollars must be non-negative, got {value}"
        )


def _check_cap(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BudgetLedgerError(
            f"{label} must be an int of microdollars, got {type(value).__name__}"
        )
    if value < 0:
        raise BudgetLedgerError(f"{label} must be non-negative, got {value}")


def parse_record(raw: Any) -> SpendRecord:
    """Validate a mapping with ``task_id``, ``day`` and ``amount_microdollars``.

    Unknown keys are rejected so that typos do not silently drop data.
    """
    if not isinstance(raw, Mapping):
        raise BudgetLedgerError(
            f"record must be a mapping, got {type(raw).__name__}"
        )
    required = ("task_id", "day", "amount_microdollars")
    missing = [key for key in required if key not in raw]
    if missing:
        raise BudgetLedgerError(f"record is missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in raw if key not in required)
    if unknown:
        raise BudgetLedgerError(f"record has unknown keys: {', '.join(unknown)}")
    return SpendRecord(
        task_id=raw["task_id"],
        day=raw["day"],
        amount_microdollars=raw["amount_microdollars"],
    )


def parse_records(raws: Iterable[Any]) -> tuple[SpendRecord, ...]:
    """Validate every mapping in ``raws``; errors name the failing index."""
    out: list[SpendRecord] = []
    for index, raw in enumerate(raws):
        try:
            out.append(parse_record(raw))
        except BudgetLedgerError as exc:
            raise BudgetLedgerError(f"record {index}: {exc}") from None
    return tuple(out)


def _validated(records: Iterable[SpendRecord]) -> list[SpendRecord]:
    checked: list[SpendRecord] = []
    for index, record in enumerate(records):
        if not isinstance(record, SpendRecord):
            raise BudgetLedgerError(
                f"record {index}: expected SpendRecord, got {type(record).__name__}"
            )
        # Re-validate in case fields were altered after construction.
        try:
            record.__post_init__()
        except BudgetLedgerError as exc:
            raise BudgetLedgerError(f"record {index}: {exc}") from None
        checked.append(record)
    return checked


def aggregate_by_task(records: Iterable[SpendRecord]) -> tuple[TaskSpend, ...]:
    """Sum amounts per task.  Output is sorted by ``task_id``.

    An empty input yields an empty tuple.
    """
    totals: dict[str, int] = {}
    for record in _validated(records):
        totals[record.task_id] = totals.get(record.task_id, 0) + record.amount_microdollars
    return tuple(
        TaskSpend(task_id=task_id, total_microdollars=totals[task_id])
        for task_id in sorted(totals)
    )


def daily_rollups(records: Iterable[SpendRecord]) -> tuple[DailyRollup, ...]:
    """Sum amounts per calendar day.  Output is sorted by ``day``.

    Each rollup carries a per-task breakdown sorted by ``task_id``.
    """
    per_day: dict[str, dict[str, int]] = {}
    for record in _validated(records):
        tasks = per_day.setdefault(record.day, {})
        tasks[record.task_id] = tasks.get(record.task_id, 0) + record.amount_microdollars
    rollups: list[DailyRollup] = []
    for day in sorted(per_day):
        tasks = per_day[day]
        by_task = tuple(
            TaskSpend(task_id=task_id, total_microdollars=tasks[task_id])
            for task_id in sorted(tasks)
        )
        rollups.append(
            DailyRollup(
                day=day,
                total_microdollars=sum(item.total_microdollars for item in by_task),
                by_task=by_task,
            )
        )
    return tuple(rollups)


def cap_breaches(
    records: Iterable[SpendRecord], caps: Mapping[str, int]
) -> tuple[CapBreach, ...]:
    """Flag tasks whose lifetime total is strictly greater than their cap.

    ``caps`` maps task id to a non-negative microdollar cap.  Tasks without a
    cap are not checked.  A total equal to the cap is not a breach.  Output is
    sorted by ``task_id``.
    """
    _validate_caps(caps)
    breaches: list[CapBreach] = []
    for spend in aggregate_by_task(records):
        cap = caps.get(spend.task_id)
        if cap is None or spend.total_microdollars <= cap:
            continue
        breaches.append(
            CapBreach(
                task_id=spend.task_id,
                day=None,
                spent_microdollars=spend.total_microdollars,
                cap_microdollars=cap,
                over_microdollars=spend.total_microdollars - cap,
            )
        )
    return tuple(breaches)


def daily_cap_breaches(
    records: Iterable[SpendRecord], caps: Mapping[str, int]
) -> tuple[CapBreach, ...]:
    """Flag (day, task) pairs whose daily total is strictly greater than the cap.

    ``caps`` maps task id to a per-day microdollar cap.  Output is sorted by
    ``day`` and then ``task_id``.
    """
    _validate_caps(caps)
    breaches: list[CapBreach] = []
    for rollup in daily_rollups(records):
        for spend in rollup.by_task:
            cap = caps.get(spend.task_id)
            if cap is None or spend.total_microdollars <= cap:
                continue
            breaches.append(
                CapBreach(
                    task_id=spend.task_id,
                    day=rollup.day,
                    spent_microdollars=spend.total_microdollars,
                    cap_microdollars=cap,
                    over_microdollars=spend.total_microdollars - cap,
                )
            )
    return tuple(breaches)


def _validate_caps(caps: object) -> None:
    if not isinstance(caps, Mapping):
        raise BudgetLedgerError(f"caps must be a mapping, got {type(caps).__name__}")
    for task_id, cap in caps.items():
        _check_task_id(task_id)
        _check_cap(cap, f"cap for task {task_id!r}")


def format_microdollars(amount: int) -> str:
    """Render microdollars as an exact USD string, e.g. ``1500000`` -> ``"$1.500000"``."""
    _check_amount(amount)
    whole, frac = divmod(amount, MICRODOLLARS_PER_USD)
    return f"${whole}.{frac:06d}"
