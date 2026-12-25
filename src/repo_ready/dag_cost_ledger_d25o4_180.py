"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a single ``workflow_cap_usd`` budget
across the steps of a workflow.  Each step follows a strict lifecycle::

    reserve(step_id, hold)  ->  settle(step_id, actual)   # remainder released
                            ->  release(step_id)          # whole hold released

Before a step runs, its expected cost is *reserved* as a hold against the
cap.  When the step finishes it is *settled* with its actual charge; any
unused part of the hold is released back to the available budget (a partial
refund).  A step that never runs can be *released* entirely.

Invariants::

    available = cap - reserved - settled >= 0

All amounts are :class:`decimal.Decimal` values rounded half-up to whole
cents; floats are rejected so arithmetic stays exact and deterministic.
Every successful operation appends an :class:`AuditEntry` carrying a
monotonically increasing sequence number and the resulting
:class:`BalanceSnapshot`.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's rules."""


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
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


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


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError("step_id must be a non-empty string")
    return step_id


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def step_state(self, step_id: str) -> str | None:
        return self._states.get(step_id)

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        step_id = _check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = _RESERVED
        self._reserved += hold
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        step_id = _check_step_id(step_id)
        charge = _to_cents("actual", actual)
        hold = self._open_hold(step_id, "settle")
        if charge > hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its reservation {hold}"
            )
        remainder = hold - charge
        self._states[step_id] = _SETTLED
        self._reserved -= hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        step_id = _check_step_id(step_id)
        hold = self._open_hold(step_id, "release")
        self._states[step_id] = _RELEASED
        self._reserved -= hold
        self._released += hold
        return self._record("release", step_id, Decimal("0.00"), hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: it has no reservation")
        if state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already {state}")
        return self._holds[step_id]

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
