"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Lifecycle
---------
A workflow has a fixed budget, ``workflow_cap_usd``.  Before a step runs it
places a *reservation hold*; once it finishes the hold is *settled* with the
actual charge, and any unused part of the hold is *released* back to the
workflow.  A hold may also be released in full without a charge (for example
when the step is skipped).  Each step moves through::

    reserved -> settled
    reserved -> released

and no other transition is allowed.  The ledger maintains::

    available = cap - reserved - settled

and refuses any reservation that would make ``available`` negative.

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so balances are exact and deterministic.  Every accepted
operation appends an :class:`AuditEntry` with a monotonically increasing
sequence number and the balance snapshot taken right after it.  Only the
Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "LedgerError",
    "to_cents",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


def to_cents(name: str, value: object) -> Decimal:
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
    seq: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


@dataclass
class _Step:
    held: Decimal
    state: str = "reserved"


class DagCostLedger:
    """Budget ledger tracking reservation holds and settlements per step."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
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

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        hold = to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(held=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = to_cents("actual", actual)
        step = self._open_step(step_id, "settle")
        if charge > step.held:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {step.held}"
            )
        remainder = step.held - charge
        step.state = "settled"
        self._reserved -= step.held
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        return self._record("release", step_id, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without a charge, returning it to the budget."""
        step = self._open_step(step_id, "release")
        step.state = "released"
        self._reserved -= step.held
        self._released += step.held
        return self._record("release", step_id, step.held)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state != "reserved":
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                snapshot=snapshot,
            )
        )
        return snapshot
