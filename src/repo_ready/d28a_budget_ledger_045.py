"""Per-task USD spend ledger with exact integer microdollar arithmetic.

Amounts are stored as integer microdollars (1 USD = 1_000_000 microdollars),
so sums are exact and never suffer from floating-point drift.  The module
offers:

* :class:`SpendRecord` - one validated spend entry (task, UTC day, amount).
* :func:`aggregate_by_task` - total spend per task, sorted by task id.
* :func:`daily_rollup` - total spend per calendar day, sorted by date.
* :func:`check_caps` - per-task cap breach flags, sorted by task id.
* :func:`usd_to_microdollars` - exact conversion of a decimal USD string.

All functions are pure: no I/O, no clocks, no global state.  Only the
standard library is used.  Invalid input raises :class:`BudgetLedgerError`
(a ``ValueError`` subclass) with a message naming the offending field.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

__all__ = [
    "MICRODOLLARS_PER_USD",
    "BudgetLedgerError",
    "CapStatus",
    "DailyTotal",
    "SpendRecord",
    "TaskTotal",
    "aggregate_by_task",
    "check_caps",
    "daily_rollup",
    "parse_spend_record",
    "usd_to_microdollars",
]

MICRODOLLARS_PER_USD = 1_000_000

_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_USD_RE = re.compile(r"^[0-9]+(\.[0-9]{1,6})?$")


class BudgetLedgerError(ValueError):
    """Raised when ledger input is malformed or out of range."""


@dataclass(frozen=True, order=True)
class SpendRecord:
    """A single validated spend entry.

    ``day`` is a :class:`datetime.date`; ``amount_microdollars`` is a
    non-negative ``int`` (``bool`` is rejected).
    """

    task_id: str
    day: _dt.date
    amount_microdollars: int

    def __post_init__(self) -> None:
        _check_task_id(self.task_id)
        _check_day(self.day)
        _check_amount(self.amount_microdollars, "amount_microdollars")


@dataclass(frozen=True)
class TaskTotal:
    """Total spend for one task."""

    task_id: str
    total_microdollars: int


@dataclass(frozen=True)
class DailyTotal:
    """Total spend across all tasks for one calendar day."""

    day: _dt.date
    total_microdollars: int


@dataclass(frozen=True)
class CapStatus:
    """Cap evaluation for one task.

    ``breached`` is true when ``spent_microdollars`` is strictly greater than
    ``cap_microdollars``.  Spending exactly equal to the cap is not a breach.
    """

    task_id: str
    spent_microdollars: int
    cap_microdollars: int
    breached: bool


def _check_task_id(value: object) -> None:
    if not isinstance(value, str):
        raise BudgetLedgerError(
            f"task_id must be a str, got {type(value).__name__}"
        )
    if not _TASK_ID_RE.fullmatch(value):
        raise BudgetLedgerError(
            "task_id must be 1-128 chars of letters, digits, '.', '_', ':' or '-', "
            "starting with a letter or digit; got "
            f"{value!r}"
        )


def _check_day(value: object) -> None:
    if not isinstance(value, _dt.date) or isinstance(value, _dt.datetime):
        raise BudgetLedgerError(
            f"day must be a datetime.date, got {type(value).__name__}"
        )


def _check_amount(value: object, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BudgetLedgerError(
            f"{field} must be an int, got {type(value).__name__}"
        )
    if value < 0:
        raise BudgetLedgerError(f"{field} must be >= 0, got {value}")


def _parse_day(value: object) -> _dt.date:
    if isinstance(value, _dt.datetime):
        raise BudgetLedgerError("day must be a date, not a datetime")
    if isinstance(value, _dt.date):
        return value
    if not isinstance(value, str) or not _DAY_RE.fullmatch(value):
        raise BudgetLedgerError(
            f"day must be a YYYY-MM-DD string or datetime.date, got {value!r}"
        )
    try:
        return _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise BudgetLedgerError(f"invalid calendar day {value!r}: {exc}") from None


def usd_to_microdollars(value: object) -> int:
    """Convert a non-negative decimal USD amount to exact integer microdollars.

    Accepts ``int`` or a decimal ``str`` with at most six fractional digits
    (e.g. ``"12.5"`` -> ``12_500_000``).  ``float`` is rejected because binary
    floats cannot represent most decimal amounts exactly.
    """
    if isinstance(value, bool):
        raise BudgetLedgerError("USD amount must not be a bool")
    if isinstance(value, int):
        if value < 0:
            raise BudgetLedgerError(f"USD amount must be >= 0, got {value}")
        return value * MICRODOLLARS_PER_USD
    if not isinstance(value, str):
        raise BudgetLedgerError(
            f"USD amount must be an int or decimal str, got {type(value).__name__}"
        )
    if not _USD_RE.fullmatch(value):
        raise BudgetLedgerError(
            f"USD amount must be a non-negative decimal with at most 6 "
            f"fractional digits, got {value!r}"
        )
    try:
        scaled = Decimal(value) * MICRODOLLARS_PER_USD
    except InvalidOperation:  # pragma: no cover - guarded by regex
        raise BudgetLedgerError(f"invalid USD amount {value!r}") from None
    return int(scaled)


def parse_spend_record(raw: object) -> SpendRecord:
    """Build a :class:`SpendRecord` from a mapping with keys ``task_id``,
    ``day`` and ``amount_microdollars`` (``day`` may be a ``YYYY-MM-DD`` str).
    """
    if not isinstance(raw, Mapping):
        raise BudgetLedgerError(
            f"spend record must be a mapping, got {type(raw).__name__}"
        )
    missing = [k for k in ("task_id", "day", "amount_microdollars") if k not in raw]
    if missing:
        raise BudgetLedgerError(f"spend record missing field(s): {', '.join(missing)}")
    extra = sorted(str(k) for k in raw if k not in ("task_id", "day", "amount_microdollars"))
    if extra:
        raise BudgetLedgerError(f"spend record has unknown field(s): {', '.join(extra)}")
    return SpendRecord(
        task_id=raw["task_id"],
        day=_parse_day(raw["day"]),
        amount_microdollars=raw["amount_microdollars"],
    )


def _as_records(records: Iterable[SpendRecord]) -> list[SpendRecord]:
    if isinstance(records, (str, bytes, Mapping)):
        raise BudgetLedgerError("records must be an iterable of SpendRecord")
    out: list[SpendRecord] = []
    for index, item in enumerate(records):
        if not isinstance(item, SpendRecord):
            raise BudgetLedgerError(
                f"records[{index}] must be a SpendRecord, got {type(item).__name__}"
            )
        out.append(item)
    return out


def aggregate_by_task(records: Iterable[SpendRecord]) -> tuple[TaskTotal, ...]:
    """Sum spend per task.  Result is sorted by ``task_id``; empty input
    yields an empty tuple.
    """
    totals: dict[str, int] = {}
    for rec in _as_records(records):
        totals[rec.task_id] = totals.get(rec.task_id, 0) + rec.amount_microdollars
    return tuple(TaskTotal(t, totals[t]) for t in sorted(totals))


def daily_rollup(records: Iterable[SpendRecord]) -> tuple[DailyTotal, ...]:
    """Sum spend per calendar day.  Result is sorted by date; empty input
    yields an empty tuple.
    """
    totals: dict[_dt.date, int] = {}
    for rec in _as_records(records):
        totals[rec.day] = totals.get(rec.day, 0) + rec.amount_microdollars
    return tuple(DailyTotal(d, totals[d]) for d in sorted(totals))


def check_caps(
    records: Iterable[SpendRecord],
    caps: Mapping[str, int],
) -> tuple[CapStatus, ...]:
    """Flag tasks whose total spend exceeds their cap.

    ``caps`` maps task ids to non-negative integer microdollar caps.  Every
    capped task appears in the result, sorted by ``task_id``; tasks with no
    records count as spending 0.  Tasks without a cap are not reported.
    """
    if not isinstance(caps, Mapping):
        raise BudgetLedgerError(f"caps must be a mapping, got {type(caps).__name__}")
    for task_id, cap in caps.items():
        _check_task_id(task_id)
        _check_amount(cap, f"cap for task {task_id!r}")
    spent = {t.task_id: t.total_microdollars for t in aggregate_by_task(records)}
    return tuple(
        CapStatus(
            task_id=task_id,
            spent_microdollars=spent.get(task_id, 0),
            cap_microdollars=caps[task_id],
            breached=spent.get(task_id, 0) > caps[task_id],
        )
        for task_id in sorted(caps)
    )
