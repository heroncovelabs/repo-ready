"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold; when it finishes the hold is settled against the
actual charge and any unused remainder is released back to the budget::

    available = cap - reserved - settled

Each step moves through ``reserved -> settled`` exactly once.  The ledger
refuses holds that would over-commit the cap, negative amounts, duplicate
reservations for a step, and settlement of a step that holds no reservation
(or charges above its hold).

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every accepted
operation appends a numbered :class:`AuditEntry`.  Only the Python standard
library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "LedgerError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would violate a ledger invariant."""


class BudgetExceededError(LedgerError):
    """Raised when a reservation would commit more than the workflow cap."""


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger operation, numbered from 1 in commit order."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal

    def to_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
        }


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time totals; ``available = cap - reserved - settled``."""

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
    """Budget ledger tracking per-step holds, settled charges and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount_usd: object) -> Decimal:
        """Place a hold for ``step_id``; return the cent-rounded hold amount."""
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._holds or step_id in self._charges:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise BudgetExceededError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        self._holds[step_id] = amount
        self._record("reserve", step_id, amount, _ZERO)
        return amount

    def settle(self, step_id: str, actual_usd: object) -> Decimal:
        """Charge ``step_id`` its actual cost; return the released remainder."""
        actual = _to_cents("actual_usd", actual_usd)
        if step_id in self._charges:
            raise LedgerError(f"step {step_id!r} is already settled")
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no reservation to settle")
        hold = self._holds[step_id]
        if actual > hold:
            raise BudgetExceededError(
                f"actual {actual} for step {step_id!r} exceeds its hold of {hold}"
            )
        del self._holds[step_id]
        released = hold - actual
        self._charges[step_id] = actual
        self._released += released
        self._record("settle", step_id, actual, released)
        return released

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), _ZERO)
        settled = sum(self._charges.values(), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            released=self._released,
            available=self._cap - reserved - settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._audit.append(AuditEntry(len(self._audit) + 1, action, step_id, amount, released))
