"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a *reservation hold* for its estimated cost; once it finishes the
hold is *settled* with the actual charge and any unused remainder is
*released* back to the workflow budget.  A hold may also be released in full
without a charge (for example when a step is skipped).

Invariants::

    reserved + settled <= cap
    available = cap - reserved - settled

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` with a monotonically increasing
sequence number and the balance snapshot after the operation.  Only the
Python standard library is used.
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
    snapshot: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: str = _RESERVED
    charge: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Track a workflow's budget cap, step holds, settled charges and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold for ``step_id``; return the cent-rounded hold amount."""
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        self._record("reserve", step_id, hold)
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the step's hold; return the released remainder."""
        charge = _to_cents("actual", actual)
        step = self._open_step(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = _SETTLED
        step.charge = charge
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        if remainder:
            self._record("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Release the step's whole hold without a charge; return the amount released."""
        step = self._open_step(step_id, "release")
        step.state = _RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        self._record("release", step_id, step.hold)
        return step.hold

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

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                snapshot=self.snapshot(),
            )
        )
