"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a fixed ``workflow_cap_usd`` budget.
Each step moves through a small state machine::

    reserve(step, hold)    -> RESERVED   (hold counts against the cap)
    settle(step, actual)   -> SETTLED    (actual is charged, hold - actual released)
    release(step)          -> RELEASED   (whole hold returned, nothing charged)

Balances always satisfy ``available = cap - reserved - settled``.  The ledger
refuses any reservation that would push committed funds past the cap, negative
amounts, a second reservation for the same step, and settling or releasing a
step that does not hold an open reservation.

All money is :class:`decimal.Decimal` rounded half-up to whole cents; floats
are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` carrying a post-operation
:class:`BalanceSnapshot`.  Only the Python standard library is used.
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

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised when an amount or state transition is rejected by the ledger."""


class StepState:
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


def to_cents(value: object, *, label: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{label} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{label} is not a valid decimal: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"{label} must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"{label} must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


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
    snapshot: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: str
    charged: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, label="workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str | None:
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

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse if it would exceed the cap."""
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents(amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold, state=StepState.RESERVED)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the step's hold and release the remainder.

        Returns the released remainder (``hold - actual``).
        """
        step = self._open_step(step_id, "settle")
        charge = to_cents(actual)
        if charge > step.hold:
            raise LedgerError(
                f"settling {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = StepState.SETTLED
        step.charged = charge
        step.released = remainder
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        if remainder:
            self._record("release_remainder", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel an open reservation, returning the whole hold to the budget."""
        step = self._open_step(step_id, "release")
        step.state = StepState.RELEASED
        step.released = step.hold
        self._reserved -= step.hold
        self._released += step.hold
        self._record("release", step_id, step.hold)
        return step.hold

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {step.state!r}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                snapshot=snapshot,
            )
        )
        return snapshot
