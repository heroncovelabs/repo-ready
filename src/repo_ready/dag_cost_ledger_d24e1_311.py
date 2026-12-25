"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Lifecycle
---------
A workflow has a fixed budget, ``workflow_cap_usd``.  Before a step runs it
places a reservation hold; the hold counts against the cap so concurrent steps
cannot over-commit the budget.  When the step finishes the hold is reconciled:

* :meth:`WorkflowCostLedger.settle` records the actual charge (which must not
  exceed the hold) and releases the unused remainder back to the budget;
* :meth:`WorkflowCostLedger.release` cancels the hold and releases all of it.

Each step id may be reserved once and reconciled once.  Balances satisfy::

    available = cap - reserved - settled

All amounts are :class:`decimal.Decimal`, rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` with a sequence number and the
resulting :class:`BalanceSnapshot`.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedgerError",
    "WorkflowCostLedger",
    "to_cents",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class CostLedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


def to_cents(name: str, value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise CostLedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise CostLedgerError(f"{name} must be finite: {value!r}")
    if number < 0:
        raise CostLedgerError(f"{name} must not be negative: {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def as_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.as_dict(),
        }


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._closed: set[str] = set()
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Total of hold remainders returned to the budget so far."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            available=self._cap - reserved - self._settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse if it would exceed the cap."""
        amount = to_cents("amount_usd", amount_usd)
        if step_id in self._holds or step_id in self._closed:
            raise CostLedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise CostLedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = amount
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the step's hold and release the rest."""
        actual = to_cents("actual_usd", actual_usd)
        hold = self._open_hold(step_id, "settle")
        if actual > hold:
            raise CostLedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {hold}"
            )
        del self._holds[step_id]
        self._closed.add(step_id)
        self._settled += actual
        released = hold - actual
        self._released += released
        return self._record("settle", step_id, actual, released)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without charging anything."""
        hold = self._open_hold(step_id, "release")
        del self._holds[step_id]
        self._closed.add(step_id)
        self._released += hold
        return self._record("release", step_id, _ZERO, hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        if step_id in self._closed:
            raise CostLedgerError(f"cannot {action} step {step_id!r}: already reconciled")
        if step_id not in self._holds:
            raise CostLedgerError(f"cannot {action} step {step_id!r}: no reservation")
        return self._holds[step_id]

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
