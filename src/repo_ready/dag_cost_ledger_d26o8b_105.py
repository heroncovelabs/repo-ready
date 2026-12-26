"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` guards a workflow budget cap.  Before a step runs
it *reserves* a hold against the cap; when the step finishes the hold is
*settled* with the actual charge and any unused remainder is released back to
the available balance.  A hold can also be *released* entirely when a step is
cancelled.  Each step follows a strict lifecycle::

    reserved -> settled
    reserved -> released

The balance invariant is ``available = cap - reserved - settled`` and the
ledger refuses any reservation that would make ``available`` negative.

All amounts are :class:`decimal.Decimal` values rounded half-up to whole
cents; floats are rejected so results are exact and deterministic.  Every
successful operation appends an :class:`AuditEntry` carrying a sequence number
and the balance snapshot after the operation.  Only the Python standard
library is used.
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
    """Point-in-time balances; ``released`` is the cumulative refunded total."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation and the balances after it."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot


@dataclass
class _Hold:
    amount: Decimal
    state: str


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
    """Track a workflow budget cap, per-step holds, settlements and refunds."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._holds: dict[str, _Hold] = {}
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

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse duplicates and over-commitment."""
        hold = _to_cents("amount", amount)
        if step_id in self._holds:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = _Hold(amount=hold, state=_RESERVED)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = _to_cents("actual", actual)
        hold = self._open_hold(step_id, "settle")
        if charge > hold.amount:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {hold.amount}"
            )
        refund = hold.amount - charge
        hold.state = _SETTLED
        self._reserved -= charge
        self._settled += charge
        self._record("settle", step_id, charge)
        self._reserved -= refund
        self._released += refund
        return self._record("release", step_id, refund)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold, returning the full amount to the budget."""
        hold = self._open_hold(step_id, "release")
        hold.state = _RELEASED
        self._reserved -= hold.amount
        self._released += hold.amount
        return self._record("release", step_id, hold.amount)

    def _open_hold(self, step_id: str, action: str) -> _Hold:
        hold = self._holds.get(step_id)
        if hold is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if hold.state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {hold.state}")
        return hold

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
