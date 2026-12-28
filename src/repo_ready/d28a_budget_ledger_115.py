"""Per-task USD spend ledger with exact microdollar arithmetic (variant d28a-115).

``summarize_ledger`` validates raw spend records, converts every amount to an
integer number of microdollars (1 USD == 1_000_000 micros) so sums are exact,
and rolls the spend up per task and per UTC calendar day.  Optional caps flag
any task or day whose total strictly exceeds its limit.

A raw record is a mapping with exactly the keys ``task_id`` (non-empty
string), ``day`` (``datetime.date`` or ``YYYY-MM-DD`` string) and
``amount_usd`` (non-negative ``int``, ``Decimal`` or decimal string with at
most six fractional digits).  Floats are rejected because they cannot carry
exact cents.  Task totals are sorted by ``task_id`` and daily totals by date.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

MICROS_PER_USD = 1_000_000

RECORD_KEYS = frozenset({"task_id", "day", "amount_usd"})

_AMOUNT_PATTERN = re.compile(r"-?\d+(?:\.\d+)?", re.ASCII)
_DAY_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)

Amount = int | Decimal | str


@dataclass(frozen=True)
class SpendRecord:
    """One validated spend entry."""

    task_id: str
    day: date
    amount_micros: int


@dataclass(frozen=True)
class TaskTotal:
    """Spend summed over every record of one task."""

    task_id: str
    total_micros: int
    record_count: int
    cap_micros: int | None
    breached: bool


@dataclass(frozen=True)
class DailyTotal:
    """Spend summed over every record of one calendar day."""

    day: date
    total_micros: int
    record_count: int
    cap_micros: int | None
    breached: bool


@dataclass(frozen=True)
class LedgerSummary:
    """Aggregated ledger: tasks sorted by ``task_id``, days by date."""

    total_micros: int
    record_count: int
    tasks: tuple[TaskTotal, ...]
    days: tuple[DailyTotal, ...]

    @property
    def breached_tasks(self) -> tuple[str, ...]:
        """Return the ids of tasks whose total exceeds their cap."""
        return tuple(task.task_id for task in self.tasks if task.breached)

    @property
    def breached_days(self) -> tuple[date, ...]:
        """Return the days whose total exceeds the daily cap."""
        return tuple(day.day for day in self.days if day.breached)


def usd_to_micros(amount: Amount, *, field: str = "amount_usd") -> int:
    """Convert a non-negative USD amount to an exact integer of microdollars.

    Raises ``TypeError`` for floats, bools and other non-amount types and
    ``ValueError`` for malformed, negative, non-finite or sub-micro amounts.
    """
    if isinstance(amount, bool) or not isinstance(amount, (int, Decimal, str)):
        raise TypeError(f"{field} must be an int, Decimal or decimal string, got {type(amount).__name__}")
    if isinstance(amount, str):
        if not _AMOUNT_PATTERN.fullmatch(amount):
            raise ValueError(f"{field} is not a plain decimal number: {amount!r}")
        value = Decimal(amount)
    elif isinstance(amount, Decimal):
        if not amount.is_finite():
            raise ValueError(f"{field} must be finite: {amount}")
        value = amount
    else:
        value = Decimal(amount)
    if value < 0:
        raise ValueError(f"{field} must be non-negative: {amount}")
    micros = value * MICROS_PER_USD
    if micros != micros.to_integral_value():
        raise ValueError(f"{field} has more than 6 decimal places: {amount}")
    return int(micros)


def format_micros(micros: int) -> str:
    """Render integer microdollars as a ``$D.DDDDDD`` string."""
    if isinstance(micros, bool) or not isinstance(micros, int):
        raise TypeError("micros must be an int")
    sign = "-" if micros < 0 else ""
    dollars, fraction = divmod(abs(micros), MICROS_PER_USD)
    return f"{sign}${dollars}.{fraction:06d}"


def parse_spend_record(raw: Mapping[str, object]) -> SpendRecord:
    """Validate one raw record and return it as a :class:`SpendRecord`."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"record must be a mapping, got {type(raw).__name__}")
    missing = RECORD_KEYS - raw.keys()
    if missing:
        raise ValueError(f"record is missing keys: {', '.join(sorted(missing))}")
    unexpected = set(raw.keys()) - RECORD_KEYS
    if unexpected:
        raise ValueError(f"record has unexpected keys: {', '.join(sorted(map(str, unexpected)))}")

    task_id = raw["task_id"]
    if not isinstance(task_id, str):
        raise TypeError(f"task_id must be a str, got {type(task_id).__name__}")
    if not task_id.strip():
        raise ValueError("task_id must be a non-empty string")

    return SpendRecord(
        task_id=task_id,
        day=_parse_day(raw["day"]),
        amount_micros=usd_to_micros(raw["amount_usd"]),  # type: ignore[arg-type]
    )


def summarize_ledger(
    records: Iterable[Mapping[str, object]],
    *,
    task_caps_usd: Mapping[str, Amount] | None = None,
    daily_cap_usd: Amount | None = None,
) -> LedgerSummary:
    """Aggregate raw spend records into per-task and per-day totals.

    ``task_caps_usd`` maps task ids to their USD cap; tasks without an entry
    are uncapped.  ``daily_cap_usd`` applies to every day.  A total breaches
    its cap only when it is strictly greater than the cap.  Invalid records
    raise ``TypeError``/``ValueError`` naming the offending record index.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    task_caps = _parse_task_caps(task_caps_usd)
    daily_cap = None if daily_cap_usd is None else usd_to_micros(daily_cap_usd, field="daily_cap_usd")

    parsed: list[SpendRecord] = []
    for index, raw in enumerate(records):
        try:
            parsed.append(parse_spend_record(raw))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc

    task_totals: defaultdict[str, int] = defaultdict(int)
    task_counts: Counter[str] = Counter()
    day_totals: defaultdict[date, int] = defaultdict(int)
    day_counts: Counter[date] = Counter()
    for record in parsed:
        task_totals[record.task_id] += record.amount_micros
        task_counts[record.task_id] += 1
        day_totals[record.day] += record.amount_micros
        day_counts[record.day] += 1

    tasks = tuple(
        TaskTotal(
            task_id=task_id,
            total_micros=total,
            record_count=task_counts[task_id],
            cap_micros=task_caps.get(task_id),
            breached=_exceeds(total, task_caps.get(task_id)),
        )
        for task_id, total in sorted(task_totals.items())
    )
    days = tuple(
        DailyTotal(
            day=day,
            total_micros=total,
            record_count=day_counts[day],
            cap_micros=daily_cap,
            breached=_exceeds(total, daily_cap),
        )
        for day, total in sorted(day_totals.items())
    )
    return LedgerSummary(
        total_micros=sum(record.amount_micros for record in parsed),
        record_count=len(parsed),
        tasks=tasks,
        days=days,
    )


def _exceeds(total: int, cap: int | None) -> bool:
    return cap is not None and total > cap


def _parse_task_caps(caps: Mapping[str, Amount] | None) -> dict[str, int]:
    if caps is None:
        return {}
    if not isinstance(caps, Mapping):
        raise TypeError("task_caps_usd must be a mapping of task_id to amount")
    parsed: dict[str, int] = {}
    for task_id, cap in caps.items():
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"task_caps_usd keys must be non-empty strings, got {task_id!r}")
        parsed[task_id] = usd_to_micros(cap, field=f"task_caps_usd[{task_id!r}]")
    return parsed


def _parse_day(value: object) -> date:
    if isinstance(value, datetime):
        raise TypeError("day must be a date or YYYY-MM-DD string, not a datetime")
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise TypeError(f"day must be a date or YYYY-MM-DD string, got {type(value).__name__}")
    if not _DAY_PATTERN.fullmatch(value):
        raise ValueError(f"day must use YYYY-MM-DD format: {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"day is not a valid calendar date: {value!r}") from None
