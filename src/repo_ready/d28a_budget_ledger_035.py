"""Aggregate per-task USD spend records into exact microdollar ledgers.

Amounts are integer microdollars (1 USD = 1_000_000 microdollars), so all sums
are exact integer arithmetic with no floating point involved.

Inputs
------
:class:`SpendRecord` is one spend event: a non-empty ``task_id``, a calendar
``day`` in ``YYYY-MM-DD`` form, and a non-negative integer ``microdollars``.
:func:`parse_spend_record` builds one from a plain mapping (for example a
decoded JSON object) and rejects malformed fields with :class:`LedgerError`.

Outputs
-------
* :func:`aggregate_by_task` returns one :class:`TaskTotal` per task, sorted by
  ``task_id``, optionally flagged against per-task caps.
* :func:`aggregate_by_day` returns one :class:`DailyTotal` per day, sorted by
  ``day``, optionally flagged against a single daily cap.

A cap is breached only when the total is strictly greater than the cap, so a
total exactly equal to its cap is not a breach.  Functions are pure: they do not
mutate their inputs, perform I/O, or depend on global state.  Only the Python
standard library is used.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "LedgerError",
    "SpendRecord",
    "TaskTotal",
    "DailyTotal",
    "parse_spend_record",
    "aggregate_by_task",
    "aggregate_by_day",
]

MICRODOLLARS_PER_USD = 1_000_000

_RECORD_KEYS = frozenset({"task_id", "day", "microdollars"})


class LedgerError(ValueError):
    """Raised when a spend record or cap is malformed."""


@dataclass(frozen=True)
class SpendRecord:
    task_id: str
    day: str
    microdollars: int

    def __post_init__(self) -> None:
        _check_task_id(self.task_id)
        _check_day(self.day)
        _check_microdollars(self.microdollars)


@dataclass(frozen=True)
class TaskTotal:
    task_id: str
    microdollars: int
    cap_microdollars: int | None
    breached: bool


@dataclass(frozen=True)
class DailyTotal:
    day: str
    microdollars: int
    cap_microdollars: int | None
    breached: bool


def _check_task_id(value: object) -> None:
    if not isinstance(value, str):
        raise LedgerError(f"task_id must be a string, got {type(value).__name__}")
    if not value.strip():
        raise LedgerError("task_id must be a non-empty string")


def _check_day(value: object) -> None:
    if not isinstance(value, str):
        raise LedgerError(f"day must be a string, got {type(value).__name__}")
    if len(value) != 10 or value[4] != "-" or value[7] != "-":
        raise LedgerError(f"day must be in YYYY-MM-DD form, got {value!r}")
    try:
        _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise LedgerError(f"day is not a valid calendar date: {value!r}") from exc


def _check_microdollars(value: object, *, label: str = "microdollars") -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LedgerError(f"{label} must be an int, got {type(value).__name__}")
    if value < 0:
        raise LedgerError(f"{label} must be non-negative, got {value}")


def _check_cap(value: object, *, label: str) -> None:
    _check_microdollars(value, label=label)


def parse_spend_record(raw: Mapping[str, object]) -> SpendRecord:
    """Build a :class:`SpendRecord` from a mapping with exactly the known keys."""
    if not isinstance(raw, Mapping):
        raise LedgerError(f"record must be a mapping, got {type(raw).__name__}")
    keys = set(raw.keys())
    missing = _RECORD_KEYS - keys
    if missing:
        raise LedgerError(f"record is missing keys: {sorted(missing)}")
    extra = keys - _RECORD_KEYS
    if extra:
        raise LedgerError(f"record has unknown keys: {sorted(map(str, extra))}")
    return SpendRecord(
        task_id=raw["task_id"],  # type: ignore[arg-type]
        day=raw["day"],  # type: ignore[arg-type]
        microdollars=raw["microdollars"],  # type: ignore[arg-type]
    )


def _materialize(records: Iterable[SpendRecord]) -> list[SpendRecord]:
    if isinstance(records, (str, bytes, Mapping)):
        raise LedgerError("records must be an iterable of SpendRecord, not a string or mapping")
    out: list[SpendRecord] = []
    for index, record in enumerate(records):
        if not isinstance(record, SpendRecord):
            raise LedgerError(
                f"records[{index}] must be a SpendRecord, got {type(record).__name__}"
            )
        out.append(record)
    return out


def _validate_caps(caps: Mapping[str, int] | None) -> dict[str, int]:
    if caps is None:
        return {}
    if not isinstance(caps, Mapping):
        raise LedgerError(f"caps must be a mapping, got {type(caps).__name__}")
    checked: dict[str, int] = {}
    for task_id, cap in caps.items():
        _check_task_id(task_id)
        _check_cap(cap, label=f"cap for task {task_id!r}")
        checked[task_id] = cap
    return checked


def aggregate_by_task(
    records: Iterable[SpendRecord],
    caps: Mapping[str, int] | None = None,
) -> tuple[TaskTotal, ...]:
    """Sum microdollars per task, sorted by ``task_id``.

    ``caps`` maps task ids to a non-negative microdollar cap.  Tasks without a
    cap are never breached.  Tasks with no records are not reported.
    """
    rows = _materialize(records)
    cap_map = _validate_caps(caps)
    totals: dict[str, int] = {}
    for record in rows:
        totals[record.task_id] = totals.get(record.task_id, 0) + record.microdollars
    result = []
    for task_id in sorted(totals):
        total = totals[task_id]
        cap = cap_map.get(task_id)
        result.append(
            TaskTotal(
                task_id=task_id,
                microdollars=total,
                cap_microdollars=cap,
                breached=cap is not None and total > cap,
            )
        )
    return tuple(result)


def aggregate_by_day(
    records: Iterable[SpendRecord],
    daily_cap: int | None = None,
) -> tuple[DailyTotal, ...]:
    """Sum microdollars per calendar day, sorted by ``day``.

    ``daily_cap`` applies to every day's total.  ``None`` means no cap.
    """
    rows = _materialize(records)
    if daily_cap is not None:
        _check_cap(daily_cap, label="daily_cap")
    totals: dict[str, int] = {}
    for record in rows:
        totals[record.day] = totals.get(record.day, 0) + record.microdollars
    return tuple(
        DailyTotal(
            day=day,
            microdollars=totals[day],
            cap_microdollars=daily_cap,
            breached=daily_cap is not None and totals[day] > daily_cap,
        )
        for day in sorted(totals)
    )
