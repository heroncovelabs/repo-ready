"""Exact-Decimal cost ledger for a multi-step workflow with reservation holds.

A :class:`WorkflowCostLedger` enforces a single ``workflow_cap_usd`` budget.
Each workflow step moves through a small state machine::

    reserve(step, hold)   -> RESERVED   (hold counts against the cap)
    settle(step, actual)  -> SETTLED    (actual is charged, hold - actual released)
    release(step)         -> RELEASED   (the whole hold is returned)

All money is :class:`decimal.Decimal`; floats are rejected and every amount is
rounded half-up to whole cents on entry, so balances are exact.  The ledger
refuses any reservation that would commit more than the cap, negative
amounts, duplicate reservations for a step, settling a step that holds no
reservation, and settling for more than the step's hold.

Every mutation appends an :class:`AuditEntry` (with a monotonically increasing
sequence number and the resulting :class:`BalanceSnapshot`) to an ordered
audit log.  Only the Python standard library is used.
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
]

_CENTS = Decimal("0.01")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


class StepState:
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite")
    if number < 0:
        raise LedgerError(f"{name} must not be negative")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances; ``available = cap - reserved - settled``."""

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
    """One ordered ledger event and the balances immediately after it."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: str


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold for ``step_id`` and return the rounded hold amount."""
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available "
                f"{available} of cap {self._cap}"
            )
        self._steps[step_id] = _Step(hold=hold, state=StepState.RESERVED)
        self._reserved += hold
        self._record("reserve", step_id, hold)
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the step's hold; return the released remainder."""
        charge = _to_cents("actual", actual)
        step = self._reserved_step(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"actual {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = StepState.SETTLED
        self._reserved -= step.hold
        self._settled += charge
        self._record("settle", step_id, charge)
        if remainder:
            self._released += remainder
            self._record("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the step's hold without charging it; return the released amount."""
        step = self._reserved_step(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        self._record("release", step_id, step.hold)
        return step.hold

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

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def _reserved_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state != StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance=self.snapshot(),
            )
        )
