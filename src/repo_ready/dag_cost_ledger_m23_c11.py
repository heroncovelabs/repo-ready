"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a fixed ``workflow_cap_usd`` across the
steps of one workflow.  Each step follows a strict lifecycle::

    reserve(step_id, amount)   -> RESERVED   (hold counts against the cap)
    settle(step_id, actual)    -> SETTLED    (actual charged, remainder released)
    release(step_id)           -> RELEASED   (whole hold returned, nothing charged)

The ledger tracks four running totals::

    reserved  = sum of holds for steps still RESERVED
    settled   = sum of actual charges for SETTLED steps
    released  = sum of hold amounts returned by settle/release
    available = cap - reserved - settled

All money is :class:`decimal.Decimal` rounded half-up to whole cents; floats,
booleans, negative values, and non-finite values are rejected.  A reservation
that would push ``reserved + settled`` past the cap is refused, as is a
duplicate reservation for a step, settling an unreserved step, or charging more
than a step's hold.  Every successful operation appends an ordered
:class:`AuditEntry` carrying the resulting :class:`BalanceSnapshot`.  Only the
Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepState",
    "WorkflowCostLedger",
    "to_cents",
]

_CENTS = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget requests, or bad transitions."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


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
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: StepState


def to_cents(value: object, *, field: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{field} must be a Decimal, int, or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{field} is not a valid decimal: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"{field} must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"{field} must not be negative: {value!r}")
    return amount.quantize(_CENTS, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Budget ledger for one workflow; see the module docstring for the model."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, field="workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        hold = to_cents(amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self._available():
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available {self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold, state=StepState.RESERVED)
        self._reserved += hold
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` for a reserved step and release the rest of its hold."""
        charge = to_cents(actual, field="actual")
        step = self._require_reserved(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"actual {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = StepState.SETTLED
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a reserved step, returning its whole hold without charging."""
        step = self._require_reserved(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, Decimal("0.00"), step.hold)

    def step_state(self, step_id: str) -> StepState:
        if step_id not in self._steps:
            raise LedgerError(f"step {step_id!r} has no reservation")
        return self._steps[step_id].state

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._available(),
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def _available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state.value}")
        return step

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
