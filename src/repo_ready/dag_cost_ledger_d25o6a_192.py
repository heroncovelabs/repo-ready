"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a fixed ``workflow_cap_usd`` budget.
Each workflow step moves through a small state machine::

    reserve(step, hold)   -> RESERVED   (hold counts against the cap)
    settle(step, actual)  -> SETTLED    (actual is charged, hold - actual released)
    release(step)         -> RELEASED   (the whole hold is returned)

The ledger refuses to commit past the cap, rejects negative amounts, duplicate
step reservations, settlements above the hold, and any transition from a step
that is not currently reserved.  Every successful operation appends an
:class:`AuditEntry` with a monotonically increasing sequence number and the
resulting :class:`BalanceSnapshot`, so replaying the same calls always yields
the same log.

All arithmetic uses :class:`decimal.Decimal`; floats are rejected and every
amount is rounded half-up to whole cents.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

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
    """Raised when a ledger operation is invalid or would exceed the cap."""


class StepState:
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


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
    snapshot: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "snapshot": self.snapshot.to_dict(),
        }


class WorkflowCostLedger:
    """Track a workflow budget cap, step holds, settled charges and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> str | None:
        return self._states.get(step_id)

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
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents("amount", amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = StepState.RESERVED
        self._reserved += hold
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        hold = self._require_reserved(step_id, "settle")
        charge = to_cents("actual", actual)
        if charge > hold:
            raise LedgerError(f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}")
        remainder = hold - charge
        self._states[step_id] = StepState.SETTLED
        self._reserved -= hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold and return it to the available budget."""
        hold = self._require_reserved(step_id, "release")
        self._states[step_id] = StepState.RELEASED
        self._reserved -= hold
        self._released += hold
        return self._record("release", step_id, Decimal("0.00"), hold)

    def _require_reserved(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if state != StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {state!r}")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                snapshot=snapshot,
            )
        )
        return snapshot
