"""Exact-Decimal cost ledger for a multi-step workflow with reservation holds.

Model
-----
A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs,
a hold is reserved for it; when the step finishes, the hold is settled against
the actual charge and any unused remainder is released back to the budget.
A hold may also be released outright when a step is cancelled::

    available = cap - reserved - settled

Each step moves through ``reserved -> settled`` or ``reserved -> released``
exactly once.  Reserving more than is available, reserving a step twice,
settling or releasing a step that holds no reservation, and settling for more
than the hold are refused with :class:`LedgerError`.

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so balances are exact and deterministic.  Every accepted
operation appends an :class:`AuditEntry` carrying a balance snapshot taken
immediately after it.  Only the Python standard library is used.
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
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite")
    if number < 0:
        raise LedgerError(f"{name} must not be negative")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of the ledger, in USD."""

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
    """One accepted ledger operation and the balances right after it."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    snapshot: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "snapshot": self.snapshot.to_dict(),
        }


class WorkflowCostLedger:
    """Budget ledger tracking per-step holds, settled charges and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._closed: dict[str, str] = {}
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - reserved - self._settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for ``step_id``."""
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._holds or step_id in self._closed:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = amount
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the step's hold and release the rest."""
        actual = _to_cents("actual_usd", actual_usd)
        hold = self._open_hold(step_id, "settle")
        if actual > hold:
            raise LedgerError(f"actual charge {actual} for step {step_id!r} exceeds its hold {hold}")
        remainder = hold - actual
        del self._holds[step_id]
        self._closed[step_id] = "settled"
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold, returning all of it to the budget."""
        hold = self._open_hold(step_id, "release")
        del self._holds[step_id]
        self._closed[step_id] = "released"
        self._released += hold
        return self._record("release", step_id, _ZERO, hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        if step_id in self._closed:
            raise LedgerError(
                f"cannot {action} step {step_id!r}: already {self._closed[step_id]}"
            )
        if step_id not in self._holds:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                snapshot=snapshot,
            )
        )
        return snapshot
