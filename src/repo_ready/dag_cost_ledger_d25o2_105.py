"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then either *settles* with its actual charge (the unused part of the hold is
released back to the budget) or *releases* the whole hold.  Committed money is
``reserved + settled`` and can never exceed the cap.

All amounts are :class:`~decimal.Decimal` values rounded to whole cents with
``ROUND_HALF_UP``; floats are rejected so binary rounding never leaks in.
Every successful operation appends an :class:`AuditEntry` carrying the
resulting :class:`BalanceSnapshot`, so the log is ordered and replayable.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget holds and invalid transitions."""


def to_cents(value: Decimal | int | str) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded to whole cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"amount is not a number: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"amount must not be negative: {value!r}")
    # copy_abs() normalizes "-0" to "0.00"; real negatives were rejected above.
    return amount.quantize(CENT, rounding=ROUND_HALF_UP).copy_abs()


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time ledger balances; ``available = cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation and the balances right after it."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass(frozen=True)
class StepRecord:
    """Lifecycle of one step's hold."""

    step_id: str
    hold: Decimal
    status: str = RESERVED
    charged: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Budget ledger for one workflow run."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, StepRecord] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step(self, step_id: str) -> StepRecord:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        """Place a hold for ``step_id``; each step may reserve only once."""
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents(amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = StepRecord(step_id, hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        record = self._open_step(step_id)
        charge = to_cents(actual)
        if charge > record.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {record.hold}"
            )
        remainder = record.hold - charge
        self._steps[step_id] = StepRecord(step_id, record.hold, SETTLED, charge, remainder)
        self._reserved -= record.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without charging anything."""
        record = self._open_step(step_id)
        self._steps[step_id] = StepRecord(
            step_id, record.hold, RELEASED, Decimal("0.00"), record.hold
        )
        self._reserved -= record.hold
        self._released += record.hold
        return self._record("release", step_id, Decimal("0.00"), record.hold)

    def _open_step(self, step_id: str) -> StepRecord:
        record = self.step(step_id)
        if record.status != RESERVED:
            raise LedgerError(f"step {step_id!r} is already {record.status}")
        return record

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(len(self._audit) + 1, action, step_id, amount, released, balance)
        )
        return balance
