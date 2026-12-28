"""Per-task USD spend ledger with exact integer microdollar arithmetic.

Amounts are stored as integer microdollars (1 USD = 1_000_000 microdollars),
so sums are exact and never involve floating point.  The module offers:

* :class:`SpendRecord` -- one validated spend entry (task, UTC day, amount).
* :func:`aggregate_by_task` -- per-task totals, sorted by task id.
* :func:`daily_rollups` -- per-(task, day) totals, sorted by task then day.
* :func:`check_task_caps` / :func:`check_daily_caps` -- cap breach flags.

Every public function validates its inputs and raises
:class:`BudgetLedgerError` (a ``ValueError``) with a descriptive message.
Functions are pure: no I/O, no global state, standard library only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date

__all__ = [
    "MICRODOLLARS_PER_USD",
    "BudgetLedgerError",
    "CapFlag",
    "DailyRollup",
    "SpendRecord",
    "TaskTotal",
    "aggregate_by_task",
    "check_daily_caps",
    "check_task_caps",
    "daily_rollups",
    "microdollars_to_usd_string",
    "parse_day",
]

MICRODOLLARS_PER_USD = 1_000_000


class BudgetLedgerError(ValueError):
    """Raised when a ledger input is malformed or out of range."""


def _check_task_id(value: object, field: str = "task_id") -> str:
    if not isinstance(value, str):
        raise BudgetLedgerError(f"{field} must be a str, got {type(value).__name__}")
    if not value or value != value.strip():
        raise BudgetLedgerError(
            f"{field} must be non-empty with no leading/trailing whitespace, got {value!r}"
        )
    return value


def _check_amount(value: object, field: str = "amount_microdollars") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BudgetLedgerError(f"{field} must be an int, got {type(value).__name__}")
    if value < 0:
        raise BudgetLedgerError(f"{field} must be >= 0, got {value}")
    return value


def parse_day(value: object) -> date:
    """Return ``value`` as a :class:`datetime.date`.

    Accepts a ``date`` (but not a ``datetime``) or an ISO ``YYYY-MM-DD`` string.
    """
    if type(value) is date:  # exact date: datetime is a subclass and is rejected
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            raise BudgetLedgerError(f"day must be YYYY-MM-DD, got {value!r}") from None
    raise BudgetLedgerError(
        f"day must be a date or YYYY-MM-DD string, got {type(value).__name__}"
    )


def microdollars_to_usd_string(amount: int) -> str:
    """Format an integer microdollar amount as an exact decimal USD string.

    Example: ``1_500_000`` -> ``"1.500000"``.
    """
    amount = _check_amount(amount)
    whole, frac = divmod(amount, MICRODOLLARS_PER_USD)
    return f"{whole}.{frac:06d}"


@dataclass(frozen=True)
class SpendRecord:
    """A single validated spend entry."""

    task_id: str
    day: date
    amount_microdollars: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_id", _check_task_id(self.task_id))
        object.__setattr__(self, "day", parse_day(self.day))
        object.__setattr__(
            self, "amount_microdollars", _check_amount(self.amount_microdollars)
        )


@dataclass(frozen=True)
class TaskTotal:
    """Total spend for one task across all records."""

    task_id: str
    total_microdollars: int


@dataclass(frozen=True)
class DailyRollup:
    """Total spend for one task on one day."""

    task_id: str
    day: date
    total_microdollars: int


@dataclass(frozen=True)
class CapFlag:
    """Result of comparing a total against a cap.

    ``breached`` is true only when ``total_microdollars`` is strictly greater
    than ``cap_microdollars``; spending exactly the cap is not a breach.
    ``day`` is ``None`` for task-level (all-time) caps.
    """

    task_id: str
    day: date | None
    total_microdollars: int
    cap_microdollars: int
    breached: bool


def _validated_records(records: Iterable[SpendRecord]) -> list[SpendRecord]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise BudgetLedgerError("records must be an iterable of SpendRecord")
    out: list[SpendRecord] = []
    for index, record in enumerate(records):
        if not isinstance(record, SpendRecord):
            raise BudgetLedgerError(
                f"records[{index}] must be a SpendRecord, got {type(record).__name__}"
            )
        out.append(record)
    return out


def aggregate_by_task(records: Iterable[SpendRecord]) -> tuple[TaskTotal, ...]:
    """Sum spend per task.  Returns totals sorted by ``task_id``; empty input gives ``()``."""
    totals: dict[str, int] = {}
    for record in _validated_records(records):
        totals[record.task_id] = totals.get(record.task_id, 0) + record.amount_microdollars
    return tuple(TaskTotal(t, totals[t]) for t in sorted(totals))


def daily_rollups(records: Iterable[SpendRecord]) -> tuple[DailyRollup, ...]:
    """Sum spend per (task, day).  Sorted by ``task_id`` then ``day``."""
    totals: dict[tuple[str, date], int] = {}
    for record in _validated_records(records):
        key = (record.task_id, record.day)
        totals[key] = totals.get(key, 0) + record.amount_microdollars
    return tuple(
        DailyRollup(task, day, totals[(task, day)])
        for task, day in sorted(totals, key=lambda k: (k[0], k[1]))
    )


def _validate_caps(caps: Mapping[str, int]) -> dict[str, int]:
    if not isinstance(caps, Mapping):
        raise BudgetLedgerError("caps must be a mapping of task_id to int cap")
    return {
        _check_task_id(task, "cap task_id"): _check_amount(cap, f"cap for {task!r}")
        for task, cap in caps.items()
    }


def check_task_caps(
    totals: Iterable[TaskTotal], caps: Mapping[str, int]
) -> tuple[CapFlag, ...]:
    """Flag each task that has a cap.  Tasks without a cap are not reported.

    Output is sorted by ``task_id``.  Caps for tasks absent from ``totals``
    are reported with a total of 0.
    """
    cap_map = _validate_caps(caps)
    spent: dict[str, int] = {}
    if isinstance(totals, (str, bytes)) or not isinstance(totals, Iterable):
        raise BudgetLedgerError("totals must be an iterable of TaskTotal")
    for index, total in enumerate(totals):
        if not isinstance(total, TaskTotal):
            raise BudgetLedgerError(
                f"totals[{index}] must be a TaskTotal, got {type(total).__name__}"
            )
        if total.task_id in spent:
            raise BudgetLedgerError(f"duplicate TaskTotal for task_id {total.task_id!r}")
        spent[total.task_id] = _check_amount(total.total_microdollars, "total_microdollars")
    return tuple(
        CapFlag(task, None, spent.get(task, 0), cap_map[task], spent.get(task, 0) > cap_map[task])
        for task in sorted(cap_map)
    )


def check_daily_caps(
    rollups: Iterable[DailyRollup], daily_cap_microdollars: int
) -> tuple[CapFlag, ...]:
    """Flag every (task, day) rollup whose total exceeds ``daily_cap_microdollars``.

    Output lists every rollup (sorted by task then day) with its ``breached``
    flag set, so callers can see both breaches and passing days.
    """
    cap = _check_amount(daily_cap_microdollars, "daily_cap_microdollars")
    flags: list[CapFlag] = []
    if isinstance(rollups, (str, bytes)) or not isinstance(rollups, Iterable):
        raise BudgetLedgerError("rollups must be an iterable of DailyRollup")
    for index, rollup in enumerate(rollups):
        if not isinstance(rollup, DailyRollup):
            raise BudgetLedgerError(
                f"rollups[{index}] must be a DailyRollup, got {type(rollup).__name__}"
            )
        total = _check_amount(rollup.total_microdollars, "total_microdollars")
        flags.append(
            CapFlag(rollup.task_id, rollup.day, total, cap, total > cap)
        )
    flags.sort(key=lambda f: (f.task_id, f.day))
    return tuple(flags)
