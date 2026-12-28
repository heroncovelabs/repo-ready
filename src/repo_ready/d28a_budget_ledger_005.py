"""Per-task USD spend aggregation in exact integer microdollars (variant d28a-005).

Amounts are kept as ``int`` microdollars (1 USD = 1_000_000 microdollars), so
sums are exact and never suffer floating-point drift.  The module offers:

* :func:`parse_record` / :class:`SpendRecord` for validated spend records,
* :func:`total_by_task` for per-task totals,
* :func:`daily_rollup` for per-day totals (with a per-task breakdown),
* :func:`cap_statuses` for total or daily cap breach flags.

All outputs are sorted deterministically (task ids ascending, days ascending),
independent of input order.  Functions have no side effects and use only the
standard library.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "MAX_AMOUNT_MICRODOLLARS",
    "BudgetLedgerError",
    "CapStatus",
    "DailyRollup",
    "SpendRecord",
    "cap_statuses",
    "daily_rollup",
    "parse_record",
    "total_by_task",
]

MICRODOLLARS_PER_USD = 1_000_000
MAX_AMOUNT_MICRODOLLARS = 2**63 - 1

_RECORD_KEYS = frozenset({"task_id", "day", "amount_microdollars"})


class BudgetLedgerError(ValueError):
    """Raised for malformed records, caps, or amounts."""


@dataclass(frozen=True)
class SpendRecord:
    """One spend event: ``amount_microdollars`` spent by ``task_id`` on ``day``."""

    task_id: str
    day: _dt.date
    amount_microdollars: int

    def __post_init__(self) -> None:
        _check_task_id(self.task_id)
        if not isinstance(self.day, _dt.date) or isinstance(self.day, _dt.datetime):
            raise BudgetLedgerError(
                f"day must be a datetime.date, not a datetime (got {type(self.day).__name__})"
            )
        _check_amount(self.amount_microdollars, "amount_microdollars")


@dataclass(frozen=True)
class DailyRollup:
    """Total spend for one ``day`` plus its per-task breakdown (sorted by task id)."""

    day: _dt.date
    total_microdollars: int
    by_task: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class CapStatus:
    """Cap evaluation for one task.

    ``day`` is ``None`` for total-period checks and the calendar day for daily
    checks.  ``breached`` is true when ``spent_microdollars > cap_microdollars``.
    """

    task_id: str
    day: _dt.date | None
    spent_microdollars: int
    cap_microdollars: int
    breached: bool
    excess_microdollars: int


def _check_task_id(task_id: object) -> None:
    if not isinstance(task_id, str):
        raise BudgetLedgerError(f"task_id must be a str, got {type(task_id).__name__}")
    if not task_id or task_id != task_id.strip():
        raise BudgetLedgerError("task_id must be non-empty with no leading or trailing whitespace")


def _check_amount(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BudgetLedgerError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise BudgetLedgerError(f"{name} must be >= 0, got {value}")
    if value > MAX_AMOUNT_MICRODOLLARS:
        raise BudgetLedgerError(f"{name} must be <= {MAX_AMOUNT_MICRODOLLARS}, got {value}")


def _parse_day(value: object) -> _dt.date:
    if isinstance(value, _dt.datetime):
        raise BudgetLedgerError("day must be a date, not a datetime")
    if isinstance(value, _dt.date):
        return value
    if isinstance(value, str):
        if len(value) != 10:
            raise BudgetLedgerError(f"day must be an ISO date YYYY-MM-DD, got {value!r}")
        try:
            return _dt.date.fromisoformat(value)
        except ValueError as exc:
            raise BudgetLedgerError(f"day must be an ISO date YYYY-MM-DD, got {value!r}") from exc
    raise BudgetLedgerError(f"day must be a date or ISO string, got {type(value).__name__}")


def parse_record(raw: object) -> SpendRecord:
    """Validate a raw mapping with keys ``task_id``, ``day`` and ``amount_microdollars``.

    ``day`` may be a :class:`datetime.date` or an ISO ``YYYY-MM-DD`` string.
    Unknown or missing keys are rejected.
    """
    if not isinstance(raw, Mapping):
        raise BudgetLedgerError(f"record must be a mapping, got {type(raw).__name__}")
    keys = set(raw.keys())
    missing = _RECORD_KEYS - keys
    if missing:
        raise BudgetLedgerError(f"record is missing keys: {sorted(missing)}")
    extra = keys - _RECORD_KEYS
    if extra:
        raise BudgetLedgerError(f"record has unknown keys: {sorted(map(str, extra))}")
    return SpendRecord(
        task_id=raw["task_id"],
        day=_parse_day(raw["day"]),
        amount_microdollars=raw["amount_microdollars"],
    )


def _as_records(records: Iterable[SpendRecord]) -> list[SpendRecord]:
    out: list[SpendRecord] = []
    for index, record in enumerate(records):
        if not isinstance(record, SpendRecord):
            raise BudgetLedgerError(
                f"records[{index}] must be a SpendRecord, got {type(record).__name__}"
            )
        out.append(record)
    return out


def _checked_sum(values: Iterable[int], label: str) -> int:
    total = 0
    for value in values:
        total += value
        if total > MAX_AMOUNT_MICRODOLLARS:
            raise BudgetLedgerError(f"{label} overflows {MAX_AMOUNT_MICRODOLLARS} microdollars")
    return total


def total_by_task(records: Iterable[SpendRecord]) -> dict[str, int]:
    """Exact per-task totals in microdollars, keys in ascending order.

    An empty input yields an empty dict.
    """
    items = _as_records(records)
    totals: dict[str, int] = {}
    for task_id in sorted({r.task_id for r in items}):
        totals[task_id] = _checked_sum(
            (r.amount_microdollars for r in items if r.task_id == task_id),
            f"total for task {task_id!r}",
        )
    return totals


def daily_rollup(records: Iterable[SpendRecord]) -> tuple[DailyRollup, ...]:
    """Per-day totals sorted by day ascending; each day lists tasks sorted by id."""
    items = _as_records(records)
    days = sorted({r.day for r in items})
    rollups: list[DailyRollup] = []
    for day in days:
        day_items = [r for r in items if r.day == day]
        per_task: list[tuple[str, int]] = []
        for task_id in sorted({r.task_id for r in day_items}):
            per_task.append(
                (
                    task_id,
                    _checked_sum(
                        (r.amount_microdollars for r in day_items if r.task_id == task_id),
                        f"spend for task {task_id!r} on {day.isoformat()}",
                    ),
                )
            )
        total = _checked_sum(
            (amount for _, amount in per_task), f"total spend on {day.isoformat()}"
        )
        rollups.append(DailyRollup(day=day, total_microdollars=total, by_task=tuple(per_task)))
    return tuple(rollups)


def _check_caps(caps: Mapping[str, int]) -> None:
    if not isinstance(caps, Mapping):
        raise BudgetLedgerError(f"caps must be a mapping, got {type(caps).__name__}")
    for task_id, cap in caps.items():
        _check_task_id(task_id)
        _check_amount(cap, f"cap for task {task_id!r}")


def cap_statuses(
    records: Iterable[SpendRecord],
    caps: Mapping[str, int],
    period: Literal["total", "daily"] = "total",
) -> tuple[CapStatus, ...]:
    """Evaluate per-task caps and flag breaches (spend strictly greater than cap).

    * ``period="total"``: one status per capped task (spend 0 if no records),
      with ``day=None``.
    * ``period="daily"``: one status per (day, task) that has records and a cap,
      ordered by day then task id.

    Tasks without a cap are ignored.  Records for capped tasks are summed exactly.
    """
    items = _as_records(records)
    _check_caps(caps)
    if period not in ("total", "daily"):
        raise BudgetLedgerError(f"period must be 'total' or 'daily', got {period!r}")

    statuses: list[CapStatus] = []

    def _status(task_id: str, day: _dt.date | None, spent: int) -> CapStatus:
        cap = caps[task_id]
        return CapStatus(
            task_id=task_id,
            day=day,
            spent_microdollars=spent,
            cap_microdollars=cap,
            breached=spent > cap,
            excess_microdollars=max(0, spent - cap),
        )

    if period == "total":
        totals = total_by_task(items)
        for task_id in sorted(caps):
            statuses.append(_status(task_id, None, totals.get(task_id, 0)))
    else:
        for rollup in daily_rollup(items):
            for task_id, spent in rollup.by_task:
                if task_id in caps:
                    statuses.append(_status(task_id, rollup.day, spent))
    return tuple(statuses)
