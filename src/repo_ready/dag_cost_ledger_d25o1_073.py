"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then is either *settled* with its actual charge (the unused part of the hold
is released back to the available balance) or *released* entirely::

    reserve(step, hold)  ->  settle(step, actual)   # releases hold - actual
                         ->  release(step)          # releases the full hold

Invariant: ``reserved + settled + available == cap`` at all times, and
``available`` never goes negative.

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` with a monotonically increasing
sequence number.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "InvalidTransitionError",
    "LedgerError",
    "WorkflowCostLedger",
    "to_cents",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for rejected ledger operations."""


class BudgetExceededError(LedgerError):
    """A reservation would commit more than the workflow cap allows."""


class InvalidTransitionError(LedgerError):
    """A step operation is not valid for the step's current state."""


def to_cents(name: str, value: object) -> Decimal:
    """Convert *value* to a non-negative Decimal rounded half-up to cents."""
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
    available: Decimal

    def to_dict(self) -> dict[str, str]:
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
    snapshot: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: str = _RESERVED


class WorkflowCostLedger:
    """Track reservations, settlements and releases against a budget cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def released_total(self) -> Decimal:
        """Sum of all hold remainders returned to the available balance."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold of *amount* for *step_id*; return the rounded hold."""
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        hold = to_cents("amount", amount)
        available = self.snapshot().available
        if hold > available:
            raise BudgetExceededError(
                f"reserving {hold} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        self._record("reserve", step_id, hold, _ZERO)
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge *actual* against the step's hold; return the released remainder."""
        step = self._open_step(step_id, "settle")
        charge = to_cents("actual", actual)
        if charge > step.hold:
            raise BudgetExceededError(
                f"actual {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = _SETTLED
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the step's hold without charging; return the released amount."""
        step = self._open_step(step_id, "release")
        step.state = _RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        self._record("release", step_id, _ZERO, step.hold)
        return step.hold

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != _RESERVED:
            raise InvalidTransitionError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                snapshot=self.snapshot(),
            )
        )
