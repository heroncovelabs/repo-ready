"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold on part of that budget; when it finishes the
hold is settled against the actual charge and any unused remainder is
released back to the workflow.  A hold can also be released outright when a
step is cancelled.  Each step id may be reserved only once and moves through
``reserved -> settled`` or ``reserved -> released``; every other transition is
rejected.

Balances::

    available = cap - reserved - settled

A reservation is refused when it exceeds ``available``, so the workflow can
never be committed past its cap.  A settlement may not exceed the step's
hold.

All money is :class:`decimal.Decimal`, rounded half-up to whole cents; floats
and negative amounts are rejected.  Every successful operation appends an
:class:`AuditEntry` with a sequential number and the resulting
:class:`BalanceSnapshot`, so replaying the same operations always yields the
same log.  Only the Python standard library is used.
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


@dataclass(frozen=True)
class BalanceSnapshot:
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
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Hold:
    amount: Decimal
    state: str = _RESERVED


def _to_cents(name: str, value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise LedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, _Hold] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id``."""
        hold_amount = _to_cents("amount", amount)
        if step_id in self._holds:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold_amount > available:
            raise LedgerError(
                f"reserving {hold_amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = _Hold(hold_amount)
        self._reserved += hold_amount
        return self._record("reserve", step_id, hold_amount, Decimal("0.00"))

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = _to_cents("actual", actual)
        hold = self._open_hold(step_id, "settle")
        if charge > hold.amount:
            raise LedgerError(
                f"settling {charge} for step {step_id!r} exceeds its reservation {hold.amount}"
            )
        remainder = hold.amount - charge
        hold.state = _SETTLED
        self._reserved -= hold.amount
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold, releasing its full amount."""
        hold = self._open_hold(step_id, "release")
        hold.state = _RELEASED
        self._reserved -= hold.amount
        self._released += hold.amount
        return self._record("release", step_id, Decimal("0.00"), hold.amount)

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

    def _open_hold(self, step_id: str, action: str) -> _Hold:
        hold = self._holds.get(step_id)
        if hold is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if hold.state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {hold.state}")
        return hold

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
