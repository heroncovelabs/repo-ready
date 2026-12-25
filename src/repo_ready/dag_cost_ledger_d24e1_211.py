"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold; once it finishes the hold is settled with the
actual charge and any unused remainder is released back to the budget::

    available = cap - reserved - settled

Every step moves through ``reserve -> settle`` exactly once.  Amounts must be
:class:`decimal.Decimal`, ``int`` or ``str`` (floats are rejected), must not be
negative, and are rounded half-up to whole cents.  Every accepted operation
appends an audit entry carrying the balance snapshot taken right after it, so
replaying the same operations always yields the same log.  Only the Python
standard library is used.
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


class LedgerError(ValueError):
    """Raised when an operation would break the ledger's invariants."""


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


class WorkflowCostLedger:
    """Budget ledger tracking per-step holds and settled charges."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse if it exceeds the available budget."""
        if step_id in self._holds or step_id in self._charges:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        amount = _to_cents("amount_usd", amount_usd)
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = amount
        return self._record("reserve", step_id, amount, Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge the actual cost of ``step_id`` and release the unused hold."""
        if step_id in self._charges:
            raise LedgerError(f"step {step_id!r} is already settled")
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no reservation to settle")
        actual = _to_cents("actual_usd", actual_usd)
        hold = self._holds[step_id]
        if actual > hold:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {hold}"
            )
        del self._holds[step_id]
        self._charges[step_id] = actual
        remainder = hold - actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), Decimal("0.00"))
        settled = sum(self._charges.values(), Decimal("0.00"))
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
