"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then is either *settled* with its actual charge (any unused part of the hold
is released back to the available balance) or *released* entirely::

    reserved  = sum of open holds
    settled   = sum of actual charges
    released  = sum of hold remainders returned to the budget
    available = cap - reserved - settled

Every amount is converted to :class:`decimal.Decimal` and rounded half-up to
whole cents; floats are rejected so results are exact and deterministic.
Each successful operation appends an :class:`AuditEntry` carrying a balance
snapshot, numbered in the order the operations happened.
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
    """Raised when an operation would violate the ledger's invariants."""


def _to_cents(name: str, value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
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
    seq: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "balance": self.balance.to_dict(),
        }


class WorkflowCostLedger:
    """Track holds and settled charges for workflow steps against a cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold for ``step_id``; return the rounded hold amount."""
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation ({self._states[step_id]})")
        hold = _to_cents("amount", amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = _RESERVED
        self._record(_RESERVED, step_id, hold)
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the step's hold; return the released remainder."""
        hold = self._open_hold(step_id, "settle")
        charge = _to_cents("actual", actual)
        if charge > hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}"
            )
        remainder = hold - charge
        del self._holds[step_id]
        self._states[step_id] = _SETTLED
        self._settled += charge
        self._released += remainder
        self._record(_SETTLED, step_id, charge)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the step's hold without charging; return the released amount."""
        hold = self._open_hold(step_id, "release")
        del self._holds[step_id]
        self._states[step_id] = _RELEASED
        self._released += hold
        self._record(_RELEASED, step_id, hold)
        return hold

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), Decimal("0.00"))
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - reserved - self._settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {state}")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        entry = AuditEntry(len(self._audit) + 1, action, step_id, amount, self.snapshot())
        self._audit.append(entry)
