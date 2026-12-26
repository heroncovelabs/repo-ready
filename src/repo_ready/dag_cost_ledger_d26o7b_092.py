"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Model
-----
A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold; when it finishes the hold is settled at the
actual charge and any unused remainder is released back to the budget.  A
hold may also be released entirely without a charge (for example when a step
is skipped).  Each step follows::

    reserve  ->  settle    (actual <= hold; hold - actual is released)
    reserve  ->  release   (the whole hold is released)

Balances::

    reserved  = sum of open holds
    settled   = sum of actual charges
    released  = sum of returned remainders
    available = cap - reserved - settled

A reservation is refused when it would make ``available`` negative, so the
workflow can never commit more than its cap.  All amounts are
:class:`decimal.Decimal` rounded half-up to whole cents; floats are rejected
so results are exact and deterministic.  Every successful operation appends
an entry to an ordered audit log carrying the balance snapshot after it.
Only the Python standard library is used.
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

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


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
        raise LedgerError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise LedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a workflow ledger, all in whole cents."""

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
    """One successful ledger operation, numbered from 1 in commit order."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot


@dataclass
class _Hold:
    amount: Decimal
    state: str = _RESERVED


class WorkflowCostLedger:
    """Track reservation holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, _Hold] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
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

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse duplicates and over-budget holds."""
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._holds:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = _Hold(amount)
        self._reserved += amount
        return self._record("reserve", step_id, amount)

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the step's hold and release the remainder."""
        actual = _to_cents("actual_usd", actual_usd)
        hold = self._open_hold(step_id, "settle")
        if actual > hold.amount:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {hold.amount}"
            )
        hold.state = _SETTLED
        self._reserved -= hold.amount
        self._settled += actual
        self._released += hold.amount - actual
        return self._record("settle", step_id, actual)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Release the step's whole hold without charging it."""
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
        self._audit.append(AuditEntry(len(self._audit) + 1, action, step_id, amount, balance))
        return balance
