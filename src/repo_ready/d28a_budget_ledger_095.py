"""Aggregate per-task USD spend records in exact integer microdollars.

Each spend record is a task identifier, an ISO calendar day (``YYYY-MM-DD``)
and a non-negative integer amount in microdollars (1 USD = 1_000_000
microdollars).  Floats are rejected so every sum is exact.

Public API
----------
:func:`parse_record`        validate one mapping into a :class:`SpendRecord`.
:func:`parse_records`       validate an iterable of mappings or records.
:func:`total_microdollars`  exact sum of a set of records.
:func:`task_totals`         per-task totals, sorted by task id.
:func:`daily_rollups`       per-day totals, sorted by day.
:func:`check_task_caps`     per-task cap breach flags, sorted by task id.
:func:`check_daily_cap`     per-day cap breach flags, sorted by day.

All validation failures raise :class:`BudgetLedgerError` (a ``ValueError``).
The module is pure: no I/O, no global state, standard library only.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BudgetLedgerError",
    "SpendRecord",
    "TaskTotal",
    "DailyRollup",
    "CapFlag",
    "parse_record",
    "parse_records",
    "total_microdollars",
    "task_totals",
    "daily_rollups",
    "check_task_caps",
    "check_daily_cap",
]

_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RECORD_KEYS = frozenset({"task_id", "day", "amount_microdollars"})


class BudgetLedgerError(ValueError):
    """Raised for malformed records, days, amounts, caps or task ids."""


@dataclass(frozen=True, slots=True)
class SpendRecord:
    """One validated spend entry."""

    task_id: str
    day: str
    amount_microdollars: int


@dataclass(frozen=True, slots=True)
class TaskTotal:
    """Total spend for one task."""

    task_id: str
    total_microdollars: int
    record_count: int


@dataclass(frozen=True, slots=True)
class DailyRollup:
    """Total spend for one calendar day."""

    day: str
    total_microdollars: int
    record_count: int


@dataclass(frozen=True, slots=True)
class CapFlag:
    """Result of comparing a total against a cap.

    ``breached`` is true when ``total_microdollars`` is strictly greater than
    ``cap_microdollars``; spending exactly the cap is not a breach.
    """

    key: str
    total_microdollars: int
    cap_microdollars: int
    breached: bool


def _check_task_id(value: object) -> str:
    if not isinstance(value, str):
        raise BudgetLedgerError(
            f"task_id must be a str, got {type(value).__name__}"
        )
    if not value or value != value.strip():
        raise BudgetLedgerError(
            "task_id must be non-empty with no leading or trailing whitespace"
        )
    return value


def _check_day(value: object) -> str:
    if not isinstance(value, str):
        raise BudgetLedgerError(f"day must be a str, got {type(value).__name__}")
    if not _DAY_RE.match(value):
        raise BudgetLedgerError(f"day must be YYYY-MM-DD, got {value!r}")
    try:
        _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise BudgetLedgerError(f"day is not a valid calendar date: {value!r}") from exc
    return value


def _check_amount(value: object, name: str = "amount_microdollars") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BudgetLedgerError(
            f"{name} must be an int, got {type(value).__name__}"
        )
    if value < 0:
        raise BudgetLedgerError(f"{name} must be non-negative, got {value}")
    return value


def parse_record(raw: Mapping[str, object] | SpendRecord) -> SpendRecord:
    """Validate a mapping (or an existing record) into a :class:`SpendRecord`."""
    if isinstance(raw, SpendRecord):
        return parse_record(
            {
                "task_id": raw.task_id,
                "day": raw.day,
                "amount_microdollars": raw.amount_microdollars,
            }
        )
    if not isinstance(raw, Mapping):
        raise BudgetLedgerError(
            f"record must be a mapping or SpendRecord, got {type(raw).__name__}"
        )
    keys = set(raw.keys())
    missing = _RECORD_KEYS - keys
    if missing:
        raise BudgetLedgerError(f"record is missing keys: {sorted(missing)}")
    extra = keys - _RECORD_KEYS
    if extra:
        raise BudgetLedgerError(f"record has unknown keys: {sorted(map(str, extra))}")
    return SpendRecord(
        task_id=_check_task_id(raw["task_id"]),
        day=_check_day(raw["day"]),
        amount_microdollars=_check_amount(raw["amount_microdollars"]),
    )


def parse_records(
    raws: Iterable[Mapping[str, object] | SpendRecord],
) -> tuple[SpendRecord, ...]:
    """Validate every entry; the first malformed entry raises with its index."""
    if isinstance(raws, (str, bytes, Mapping)) or not isinstance(raws, Iterable):
        raise BudgetLedgerError("records must be an iterable of records")
    out: list[SpendRecord] = []
    for index, raw in enumerate(raws):
        try:
            out.append(parse_record(raw))
        except BudgetLedgerError as exc:
            raise BudgetLedgerError(f"record {index}: {exc}") from exc
    return tuple(out)


def total_microdollars(records: Iterable[SpendRecord]) -> int:
    """Exact integer sum of ``amount_microdollars`` (0 for no records)."""
    return sum(r.amount_microdollars for r in parse_records(records))


def task_totals(records: Iterable[SpendRecord]) -> tuple[TaskTotal, ...]:
    """Per-task totals sorted ascending by ``task_id``."""
    sums: dict[str, list[int]] = {}
    for r in parse_records(records):
        bucket = sums.setdefault(r.task_id, [0, 0])
        bucket[0] += r.amount_microdollars
        bucket[1] += 1
    return tuple(
        TaskTotal(task_id=tid, total_microdollars=t, record_count=n)
        for tid, (t, n) in sorted(sums.items())
    )


def daily_rollups(records: Iterable[SpendRecord]) -> tuple[DailyRollup, ...]:
    """Per-day totals sorted ascending by ISO day."""
    sums: dict[str, list[int]] = {}
    for r in parse_records(records):
        bucket = sums.setdefault(r.day, [0, 0])
        bucket[0] += r.amount_microdollars
        bucket[1] += 1
    return tuple(
        DailyRollup(day=d, total_microdollars=t, record_count=n)
        for d, (t, n) in sorted(sums.items())
    )


def _flag(key: str, total: int, cap: int) -> CapFlag:
    return CapFlag(
        key=key,
        total_microdollars=total,
        cap_microdollars=cap,
        breached=total > cap,
    )


def check_task_caps(
    records: Iterable[SpendRecord],
    caps: Mapping[str, int],
) -> tuple[CapFlag, ...]:
    """Flag each capped task whose total exceeds its cap.

    Every task named in ``caps`` gets a flag, even with no spend (total 0).
    Spend on tasks without a cap is ignored.  Output is sorted by task id.
    """
    if not isinstance(caps, Mapping):
        raise BudgetLedgerError("caps must be a mapping of task_id to microdollars")
    checked: dict[str, int] = {}
    for task_id, cap in caps.items():
        checked[_check_task_id(task_id)] = _check_amount(cap, "cap")
    totals = {t.task_id: t.total_microdollars for t in task_totals(records)}
    return tuple(
        _flag(tid, totals.get(tid, 0), cap) for tid, cap in sorted(checked.items())
    )


def check_daily_cap(
    records: Iterable[SpendRecord],
    daily_cap_microdollars: int,
) -> tuple[CapFlag, ...]:
    """Flag every day whose total exceeds ``daily_cap_microdollars``.

    Only days with spend appear.  Output is sorted by ISO day.
    """
    cap = _check_amount(daily_cap_microdollars, "daily cap")
    return tuple(
        _flag(d.day, d.total_microdollars, cap) for d in daily_rollups(records)
    )
