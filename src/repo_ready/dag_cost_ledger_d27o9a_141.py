"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a fixed ``workflow_cap_usd`` budget.
Before a step runs it places a reservation hold (:meth:`~WorkflowCostLedger.reserve`);
when the step finishes the hold is reconciled against the actual charge
(:meth:`~WorkflowCostLedger.settle`) and any unused remainder is released back
to the available balance.  A hold can also be dropped without a charge
(:meth:`~WorkflowCostLedger.release`).

All money is :class:`~decimal.Decimal` rounded to whole cents with
``ROUND_HALF_UP``; floats are refused so no binary rounding error can enter
the ledger.  Every successful operation appends an :class:`AuditEntry` holding
a :class:`BalanceSnapshot` taken right after the operation, so the log is
ordered and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget requests or bad transitions."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances at one point in time.

    ``available`` is ``cap - reserved - settled``; ``released`` is the running
    total of holds returned to the budget.
    """

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, numbered from 1 in execution order."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


def to_cents(value: Decimal | int | str) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"invalid amount: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"amount must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds and reconciliation."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, StepState] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> StepState | None:
        return self._states.get(step_id)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``; refuses duplicates and over-commitment."""
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents(amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = StepState.RESERVED
        self._reserved += hold
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual: Decimal | int | str) -> AuditEntry:
        """Charge ``actual`` against the step's hold and release the remainder."""
        hold = self._open_hold(step_id, "settle")
        charge = to_cents(actual)
        if charge > hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}"
            )
        remainder = hold - charge
        self._states[step_id] = StepState.SETTLED
        self._reserved -= hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> AuditEntry:
        """Drop the step's hold without charging anything."""
        hold = self._open_hold(step_id, "release")
        self._states[step_id] = StepState.RELEASED
        self._reserved -= hold
        self._released += hold
        return self._record("release", step_id, Decimal("0.00"), hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: it was never reserved")
        if state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already {state.value}")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._log.append(entry)
        return entry
