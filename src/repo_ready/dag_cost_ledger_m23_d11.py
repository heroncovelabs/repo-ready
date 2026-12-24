"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then either *settles* its actual charge (releasing any unused remainder of the
hold back to the available budget) or *releases* the whole hold.

Invariant::

    available = cap - reserved - settled >= 0

All amounts are :class:`decimal.Decimal`; floats are rejected.  Inputs are
rounded half-up to whole cents on entry, so every later sum and difference is
exact.  Every successful operation appends an :class:`AuditEntry` carrying a
:class:`BalanceSnapshot` taken right after the operation; failed operations
leave the ledger and its audit log untouched.  Only the Python standard
library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedgerError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class CostLedgerError(ValueError):
    """Raised when an operation would violate the ledger's rules."""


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
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise CostLedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise CostLedgerError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise CostLedgerError(f"{name} must not be negative, got {value!r}")
    try:
        return number.quantize(_CENTS, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise CostLedgerError(f"{name} is too large to represent in cents: {value!r}") from None


class WorkflowCostLedger:
    """Budget ledger tracking per-step holds and settled charges."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._settled = _ZERO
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
            available=self._cap - reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        hold = _to_cents("amount", amount)
        if step_id in self._states:
            raise CostLedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise CostLedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = _RESERVED
        return self._record("reserve", step_id, hold, released=_ZERO)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` for a reserved step and release the unused hold."""
        charge = _to_cents("actual", actual)
        hold = self._open_hold(step_id, "settle")
        if charge > hold:
            raise CostLedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its reservation {hold}"
            )
        del self._holds[step_id]
        self._states[step_id] = _SETTLED
        self._settled += charge
        return self._record("settle", step_id, charge, released=hold - charge)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a reserved step, returning its whole hold to the budget."""
        hold = self._open_hold(step_id, "release")
        del self._holds[step_id]
        self._states[step_id] = _RELEASED
        return self._record("release", step_id, _ZERO, released=hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise CostLedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if state != _RESERVED:
            raise CostLedgerError(f"cannot {action} step {step_id!r}: already {state}")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> BalanceSnapshot:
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
