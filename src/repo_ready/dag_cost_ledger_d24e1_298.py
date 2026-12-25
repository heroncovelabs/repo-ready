"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a single ``workflow_cap_usd`` budget
across the steps of a workflow.  Each step follows a strict lifecycle::

    reserve(step, hold)  ->  settle(step, actual)   # remainder released
                         ->  release(step)          # whole hold released

A reservation places a hold against the cap.  Settlement converts the hold
into an actual charge; whatever part of the hold was not spent is released
back to the available balance (a partial refund).  The ledger never lets
``reserved + settled`` exceed the cap.

All amounts are :class:`decimal.Decimal` values rounded half-up to whole
cents; floats are rejected so every result is exact and deterministic.
Every successful operation appends an :class:`AuditEntry` with a monotonically
increasing sequence number and the resulting :class:`BalanceSnapshot`.
Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepState",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


@dataclass(frozen=True)
class BalanceSnapshot:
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
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "balance": self.balance.to_dict(),
        }


@dataclass
class _Step:
    hold: Decimal
    state: StepState
    charge: Decimal = Decimal("0.00")


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise LedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> StepState | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold, state=StepState.RESERVED)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = _to_cents("actual", actual)
        step = self._reserved_step(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"settling {charge} for step {step_id!r} exceeds its hold of {step.hold}"
            )
        remainder = step.hold - charge
        step.state = StepState.SETTLED
        step.charge = charge
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        return self._record("release", step_id, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a step's reservation and return its whole hold to the budget."""
        step = self._reserved_step(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, step.hold)

    def _reserved_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state.value}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance=balance,
            )
        )
        return balance
