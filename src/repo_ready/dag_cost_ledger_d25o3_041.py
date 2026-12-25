"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Model
-----
A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it *reserves* a hold against the cap; when it finishes the hold is *settled*
with the actual charge and any unused remainder is released back to the
available balance.  A hold may also be *released* in full when the step is
cancelled.  Each step moves through exactly one lifecycle::

    reserved -> settled
    reserved -> released

Balances always satisfy::

    available = cap - reserved - settled

All arithmetic uses :class:`decimal.Decimal`; floats are rejected so results
are exact and deterministic.  Amounts are rounded half-up to whole cents on
entry.  Every successful operation appends an :class:`AuditEntry` carrying a
post-operation :class:`BalanceSnapshot`; failed operations change nothing.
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
    "to_cents",
]

_CENT = Decimal("0.01")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an amount or ledger transition is invalid."""


def to_cents(value: object, label: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents.

    Accepts :class:`Decimal`, :class:`int` and numeric strings; rejects floats,
    booleans, non-finite values and negative amounts.
    """
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{label} must be a Decimal, int or numeric string, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{label} is not a valid number: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"{label} must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"{label} must not be negative: {value!r}")
    return amount.quantize(_CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time ledger balances, all in cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as fixed-order strings for deterministic output."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation and the balances after it."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    snapshot: BalanceSnapshot


@dataclass
class _Step:
    reserved: Decimal
    state: str = _RESERVED


class WorkflowCostLedger:
    """Budget ledger tracking per-step holds, settled charges and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Audit entries in the order the operations happened."""
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents(amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(f"reserving {hold} for step {step_id!r} exceeds available budget {available}")
        self._steps[step_id] = _Step(reserved=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        step = self._open_step(step_id, "settle")
        charge = to_cents(actual, "actual")
        if charge > step.reserved:
            raise LedgerError(f"actual charge {charge} for step {step_id!r} exceeds its reservation {step.reserved}")
        remainder = step.reserved - charge
        step.state = _SETTLED
        self._reserved -= step.reserved
        self._settled += charge
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold, returning the whole amount to available."""
        step = self._open_step(step_id, "release")
        step.state = _RELEASED
        self._reserved -= step.reserved
        return self._record("release", step_id, Decimal("0.00"), step.reserved)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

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
