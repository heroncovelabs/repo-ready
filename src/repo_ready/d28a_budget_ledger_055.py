"""Aggregate per-task USD spend records into exact microdollar ledgers.

Money is held as integer microdollars (1 USD = 1_000_000 microdollars), so
sums are exact and deterministic.  Floats are never accepted; USD amounts given
as text are converted exactly and may carry at most six decimal places.

Public API
----------
:class:`SpendRecord`
    One validated spend event: task id, calendar day, non-negative microdollars.
:func:`parse_spend_record`
    Build a :class:`SpendRecord` from a mapping with either ``microdollars``
    (int) or ``usd`` (str/Decimal) plus ``task_id`` and ``day``.
:func:`aggregate_by_task`
    Per-task totals, sorted by task id.
:func:`daily_rollups`
    Per-day totals, sorted chronologically.
:func:`check_caps`
    Cap breach flags for tasks whose spend strictly exceeds their cap,
    sorted by task id.

Only the Python standard library is used; there are no side effects.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

MICRODOLLARS_PER_USD = 1_000_000

_USD_PATTERN = re.compile(r"^(\d+)(?:\.(\d{1,6}))?$")
_DAY_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class BudgetLedgerError(ValueError):
    """Raised when a spend record, cap, or amount is malformed."""


@dataclass(frozen=True, slots=True)
class SpendRecord:
    """One spend event attributed to a task on a given day."""

    task_id: str
    day: date
    microdollars: int

    def __post_init__(self) -> None:
        _check_task_id(self.task_id)
        if not isinstance(self.day, date):
            raise BudgetLedgerError(f"day must be a datetime.date, got {type(self.day).__name__}")
        _check_microdollars(self.microdollars, "microdollars")


@dataclass(frozen=True, slots=True)
class TaskSpend:
    """Total spend recorded for one task."""

    task_id: str
    total_microdollars: int
    record_count: int


@dataclass(frozen=True, slots=True)
class DailyRollup:
    """Total spend recorded on one calendar day."""

    day: date
    total_microdollars: int
    record_count: int


@dataclass(frozen=True, slots=True)
class CapBreach:
    """A task whose spend strictly exceeds its cap."""

    task_id: str
    cap_microdollars: int
    spent_microdollars: int
    excess_microdollars: int


def usd_to_microdollars(amount: str | Decimal) -> int:
    """Convert a USD amount to exact integer microdollars.

    Accepts a decimal string such as ``"1.25"`` or a :class:`Decimal`.
    Floats, negatives, and amounts with more than six decimal places are rejected.
    """
    if isinstance(amount, bool):
        raise BudgetLedgerError("USD amount must be a string or Decimal, not bool")
    if isinstance(amount, Decimal):
        if not amount.is_finite():
            raise BudgetLedgerError("USD amount must be finite")
        if amount < 0:
            raise BudgetLedgerError("USD amount must be non-negative")
        text = format(amount, "f")
    elif isinstance(amount, str):
        text = amount.strip()
    else:
        raise BudgetLedgerError(
            f"USD amount must be a string or Decimal, got {type(amount).__name__}"
        )
    match = _USD_PATTERN.match(text)
    if match is None:
        raise BudgetLedgerError(
            f"invalid USD amount {amount!r}: expected non-negative decimal with at most 6 places"
        )
    whole, frac = match.group(1), match.group(2) or ""
    return int(whole) * MICRODOLLARS_PER_USD + int(frac.ljust(6, "0"))


def parse_spend_record(raw: Mapping[str, object]) -> SpendRecord:
    """Build a :class:`SpendRecord` from a mapping.

    Required keys: ``task_id`` (str), ``day`` (``YYYY-MM-DD`` str or date).
    Exactly one of ``microdollars`` (int) or ``usd`` (str/Decimal) is required.
    """
    if not isinstance(raw, Mapping):
        raise BudgetLedgerError(f"spend record must be a mapping, got {type(raw).__name__}")
    unknown = set(raw) - {"task_id", "day", "microdollars", "usd"}
    if unknown:
        raise BudgetLedgerError(f"unknown spend record keys: {sorted(map(str, unknown))}")
    if "task_id" not in raw:
        raise BudgetLedgerError("spend record is missing 'task_id'")
    if "day" not in raw:
        raise BudgetLedgerError("spend record is missing 'day'")
    has_micro = "microdollars" in raw
    has_usd = "usd" in raw
    if has_micro == has_usd:
        raise BudgetLedgerError("spend record needs exactly one of 'microdollars' or 'usd'")

    day_value = raw["day"]
    if isinstance(day_value, str):
        day = _parse_day(day_value)
    elif isinstance(day_value, date):
        day = day_value
    else:
        raise BudgetLedgerError(f"day must be a 'YYYY-MM-DD' string or date, got {type(day_value).__name__}")

    if has_micro:
        micro_value = raw["microdollars"]
        if isinstance(micro_value, bool) or not isinstance(micro_value, int):
            raise BudgetLedgerError("microdollars must be an int")
        micro = micro_value
    else:
        micro = usd_to_microdollars(raw["usd"])  # type: ignore[arg-type]

    task_id = raw["task_id"]
    if not isinstance(task_id, str):
        raise BudgetLedgerError(f"task_id must be a string, got {type(task_id).__name__}")
    return SpendRecord(task_id=task_id, day=day, microdollars=micro)


def aggregate_by_task(records: Iterable[SpendRecord]) -> tuple[TaskSpend, ...]:
    """Sum spend per task.  Output is sorted by ``task_id``; empty input gives ``()``."""
    totals: dict[str, list[int]] = {}
    for record in _validated(records):
        entry = totals.setdefault(record.task_id, [0, 0])
        entry[0] += record.microdollars
        entry[1] += 1
    return tuple(
        TaskSpend(task_id=task_id, total_microdollars=total, record_count=count)
        for task_id, (total, count) in sorted(totals.items())
    )


def daily_rollups(records: Iterable[SpendRecord]) -> tuple[DailyRollup, ...]:
    """Sum spend per calendar day.  Output is sorted chronologically; empty input gives ``()``."""
    totals: dict[date, list[int]] = {}
    for record in _validated(records):
        entry = totals.setdefault(record.day, [0, 0])
        entry[0] += record.microdollars
        entry[1] += 1
    return tuple(
        DailyRollup(day=day, total_microdollars=total, record_count=count)
        for day, (total, count) in sorted(totals.items())
    )


def check_caps(
    records: Iterable[SpendRecord], caps: Mapping[str, int]
) -> tuple[CapBreach, ...]:
    """Flag tasks whose total spend is strictly greater than their cap.

    ``caps`` maps task id to a non-negative integer cap in microdollars.  Spend
    exactly equal to the cap is not a breach.  Tasks without a cap are ignored;
    output is sorted by task id.
    """
    if not isinstance(caps, Mapping):
        raise BudgetLedgerError(f"caps must be a mapping, got {type(caps).__name__}")
    for task_id, cap in caps.items():
        _check_task_id(task_id)
        _check_microdollars(cap, f"cap for task {task_id!r}")
    breaches = []
    for spend in aggregate_by_task(records):
        cap = caps.get(spend.task_id)
        if cap is None or spend.total_microdollars <= cap:
            continue
        breaches.append(
            CapBreach(
                task_id=spend.task_id,
                cap_microdollars=cap,
                spent_microdollars=spend.total_microdollars,
                excess_microdollars=spend.total_microdollars - cap,
            )
        )
    return tuple(breaches)


def _validated(records: Iterable[SpendRecord]) -> list[SpendRecord]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise BudgetLedgerError("records must be an iterable of SpendRecord")
    items = list(records)
    for item in items:
        if not isinstance(item, SpendRecord):
            raise BudgetLedgerError(f"expected SpendRecord, got {type(item).__name__}")
    return items


def _check_task_id(task_id: object) -> None:
    if not isinstance(task_id, str):
        raise BudgetLedgerError(f"task_id must be a string, got {type(task_id).__name__}")
    if not task_id or task_id != task_id.strip():
        raise BudgetLedgerError(f"task_id must be non-empty without surrounding whitespace: {task_id!r}")


def _check_microdollars(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BudgetLedgerError(f"{label} must be an int, got {type(value).__name__}")
    if value < 0:
        raise BudgetLedgerError(f"{label} must be non-negative, got {value}")


def _parse_day(text: str) -> date:
    if _DAY_PATTERN.match(text) is None:
        raise BudgetLedgerError(f"day must be 'YYYY-MM-DD', got {text!r}")
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise BudgetLedgerError(f"invalid calendar day {text!r}: {exc}") from exc
