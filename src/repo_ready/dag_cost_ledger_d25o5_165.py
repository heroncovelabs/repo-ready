"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks spend for one workflow against a fixed
budget cap (``workflow_cap_usd``).  Each step moves through a small state
machine::

    reserve(step, hold)   -> RESERVED   (hold counts against the cap)
    settle(step, actual)  -> SETTLED    (actual is charged, hold - actual released)
    release(step)         -> RELEASED   (the whole hold is released)

Invariants
----------
* ``available = cap - reserved - settled`` never goes negative; a reservation
  that would exceed the cap is refused.
* Amounts must be non-negative and are rounded half-up to whole cents.  Floats
  are rejected so all arithmetic stays exact :class:`decimal.Decimal`.
* A step can be reserved only once; only a ``RESERVED`` step can be settled or
  released, and a settlement may not exceed its hold.

Every successful operation appends an :class:`AuditEntry` with a monotonically
increasing sequence number and the resulting :class:`BalanceSnapshot`, so the
log is deterministic for a given sequence of calls.  Only the Python standard
library is used.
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
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would violate a ledger invariant."""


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
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: StepState


def to_cents(value: object, *, field: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)):
        raise LedgerError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    try:
        amount = Decimal(value) if isinstance(value, (int, str)) else value
    except InvalidOperation as exc:
        raise LedgerError(f"{field} is not a valid decimal: {value!r}") from exc
    if not isinstance(amount, Decimal) or not amount.is_finite():
        raise LedgerError(f"{field} must be a finite decimal: {value!r}")
    if amount < 0:
        raise LedgerError(f"{field} must be non-negative: {value!r}")
    return amount.quantize(_CENTS, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Budget ledger for one workflow run; see the module docstring."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, field="workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> StepState | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: object) -> AuditEntry:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        hold = to_cents(amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold, state=StepState.RESERVED)
        self._reserved += hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: object) -> AuditEntry:
        """Charge ``actual`` for a reserved step and release the unused hold."""
        charge = to_cents(actual, field="actual")
        step = self._require_reserved(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"actual {charge} for step {step_id!r} exceeds its reservation {step.hold}"
            )
        remainder = step.hold - charge
        step.state = StepState.SETTLED
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel a reserved step, returning its whole hold to the budget."""
        step = self._require_reserved(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, _ZERO, step.hold)

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {step.state.value}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._audit.append(entry)
        return entry
