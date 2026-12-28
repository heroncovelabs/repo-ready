"""Aggregate per-task USD spend records in exact integer microdollars.

Spend is recorded as :class:`SpendRecord` values: a task identifier, the UTC
calendar day the spend belongs to, and a non-negative integer amount in
microdollars (1 USD = 1_000_000 microdollars).  Integers keep every sum exact
and deterministic; floats and booleans are rejected.

Public API
----------
- :func:`coerce_record` validates a ``SpendRecord`` or mapping.
- :func:`aggregate_by_task` returns one :class:`TaskTotal` per task, sorted by
  ``task_id``.
- :func:`daily_rollups` returns one :class:`DailyRollup` per day, sorted by day.
- :func:`task_cap_breaches` flags tasks whose total exceeds a per-task cap.
- :func:`daily_cap_breaches` flags days whose total exceeds a daily cap.

A total equal to its cap is not a breach.  Functions never mutate their inputs
and perform no I/O.  Only the Python standard library is used.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Union

MICRODOLLARS_PER_USD = 1_000_000

RecordLike = Union["SpendRecord", Mapping[str, Any]]


@dataclass(frozen=True)
class SpendRecord:
    """One spend event attributed to a task on a given UTC day."""

    task_id: str
    day: _dt.date
    microdollars: int

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(self.day, _dt.date) or isinstance(self.day, _dt.datetime):
            raise ValueError("day must be a datetime.date")
        _check_amount(self.microdollars, "microdollars")


@dataclass(frozen=True)
class TaskTotal:
    """Sum of all spend for one task."""

    task_id: str
    total_microdollars: int
    record_count: int


@dataclass(frozen=True)
class DailyRollup:
    """Sum of all spend recorded on one day."""

    day: _dt.date
    total_microdollars: int
    record_count: int


@dataclass(frozen=True)
class CapBreach:
    """A total that exceeds its cap.

    ``subject`` is the task identifier for task breaches, or the ISO date
    string for daily breaches.  ``excess_microdollars`` is ``total - cap``.
    """

    scope: str
    subject: str
    total_microdollars: int
    cap_microdollars: int
    excess_microdollars: int


def _check_amount(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _parse_day(value: object) -> _dt.date:
    if isinstance(value, _dt.datetime):
        raise ValueError("day must be a date, not a datetime")
    if isinstance(value, _dt.date):
        return value
    if isinstance(value, str):
        try:
            return _dt.date.fromisoformat(value)
        except ValueError:
            raise ValueError(f"day must be an ISO date YYYY-MM-DD, got {value!r}") from None
    raise ValueError(f"day must be a date or ISO string, got {type(value).__name__}")


def coerce_record(record: RecordLike) -> SpendRecord:
    """Validate a :class:`SpendRecord` or a mapping with keys
    ``task_id``, ``day`` and ``microdollars`` and return a ``SpendRecord``.

    ``day`` may be a ``datetime.date`` or an ISO ``YYYY-MM-DD`` string.
    Extra keys and missing keys are errors.
    """
    if isinstance(record, SpendRecord):
        return record
    if not isinstance(record, Mapping):
        raise ValueError(
            f"record must be a SpendRecord or mapping, got {type(record).__name__}"
        )
    expected = {"task_id", "day", "microdollars"}
    keys = set(record.keys())
    missing = sorted(expected - keys)
    if missing:
        raise ValueError(f"record is missing keys: {', '.join(missing)}")
    extra = sorted(str(k) for k in keys - expected)
    if extra:
        raise ValueError(f"record has unknown keys: {', '.join(extra)}")
    task_id = record["task_id"]
    if not isinstance(task_id, str):
        raise ValueError("task_id must be a non-empty string")
    return SpendRecord(
        task_id=task_id,
        day=_parse_day(record["day"]),
        microdollars=record["microdollars"],
    )


def _coerce_all(records: Iterable[RecordLike]) -> list[SpendRecord]:
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must be an iterable of records, not a single value")
    return [coerce_record(r) for r in records]


def aggregate_by_task(records: Iterable[RecordLike]) -> tuple[TaskTotal, ...]:
    """Return per-task totals sorted by ``task_id``.  Empty input gives ``()``."""
    sums: dict[str, list[int]] = {}
    for rec in _coerce_all(records):
        entry = sums.setdefault(rec.task_id, [0, 0])
        entry[0] += rec.microdollars
        entry[1] += 1
    return tuple(
        TaskTotal(task_id=task_id, total_microdollars=total, record_count=count)
        for task_id, (total, count) in sorted(sums.items())
    )


def daily_rollups(records: Iterable[RecordLike]) -> tuple[DailyRollup, ...]:
    """Return per-day totals sorted by day.  Empty input gives ``()``."""
    sums: dict[_dt.date, list[int]] = {}
    for rec in _coerce_all(records):
        entry = sums.setdefault(rec.day, [0, 0])
        entry[0] += rec.microdollars
        entry[1] += 1
    return tuple(
        DailyRollup(day=day, total_microdollars=total, record_count=count)
        for day, (total, count) in sorted(sums.items())
    )


def task_cap_breaches(
    records: Iterable[RecordLike], caps: Mapping[str, int]
) -> tuple[CapBreach, ...]:
    """Flag tasks whose total spend is strictly greater than their cap.

    ``caps`` maps task_id to a non-negative integer cap in microdollars.
    Tasks without a cap are not checked.  A cap for a task with no records is
    compared against a total of zero.  Output is sorted by ``task_id``.
    """
    if not isinstance(caps, Mapping):
        raise ValueError("caps must be a mapping of task_id to microdollars")
    for task_id, cap in caps.items():
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("cap task_id must be a non-empty string")
        _check_amount(cap, f"cap for task {task_id!r}")
    totals = {t.task_id: t.total_microdollars for t in aggregate_by_task(records)}
    breaches = []
    for task_id in sorted(caps):
        total = totals.get(task_id, 0)
        cap = caps[task_id]
        if total > cap:
            breaches.append(
                CapBreach("task", task_id, total, cap, total - cap)
            )
    return tuple(breaches)


def daily_cap_breaches(
    records: Iterable[RecordLike], daily_cap_microdollars: int
) -> tuple[CapBreach, ...]:
    """Flag days whose total spend is strictly greater than the daily cap.

    Output is sorted by day.  ``subject`` is the ISO date string.
    """
    _check_amount(daily_cap_microdollars, "daily_cap_microdollars")
    breaches = []
    for rollup in daily_rollups(records):
        if rollup.total_microdollars > daily_cap_microdollars:
            breaches.append(
                CapBreach(
                    "daily",
                    rollup.day.isoformat(),
                    rollup.total_microdollars,
                    daily_cap_microdollars,
                    rollup.total_microdollars - daily_cap_microdollars,
                )
            )
    return tuple(breaches)
