"""Exact-Decimal cost ledger for a multi-step workflow with reservation holds.

A :class:`WorkflowCostLedger` enforces a fixed ``workflow_cap_usd`` budget.
Each step moves through a small state machine::

    reserve(step, hold)   -> RESERVED   (hold counts against the cap)
    settle(step, actual)  -> SETTLED    (actual is charged, hold - actual released)
    release(step)         -> RELEASED   (the whole hold is released, nothing charged)

The balance invariant is ``available = cap - reserved - settled``; a
reservation that would make ``available`` negative is refused.  Amounts are
:class:`decimal.Decimal`, ``int`` or ``str`` (floats are rejected) and are
rounded half-up to whole cents.  Every successful operation appends an
:class:`AuditEntry` carrying a sequence number and the resulting
:class:`BalanceSnapshot`, so replaying the same calls yields the same log.
Only the Python standard library is used.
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
]

_CENTS = Decimal("0.01")


class LedgerError(ValueError):
    """Raised when an operation would violate the budget or the step lifecycle."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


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
    balance: BalanceSnapshot


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite, got {value!r}")
    if number.is_signed():
        raise LedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, StepState] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._log: list[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Total of hold remainders returned to the budget so far."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> StepState | None:
        return self._states.get(step_id)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> Decimal:
        """Place a hold for ``step_id``; return the hold rounded to cents."""
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        hold = _to_cents("amount_usd", amount_usd)
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = StepState.RESERVED
        self._reserved += hold
        self._record("reserve", step_id, hold)
        return hold

    def settle(self, step_id: str, actual_usd: object) -> Decimal:
        """Charge ``actual_usd`` against the hold; return the released remainder."""
        hold = self._open_hold(step_id, "settle")
        actual = _to_cents("actual_usd", actual_usd)
        if actual > hold:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {hold}"
            )
        remainder = hold - actual
        self._states[step_id] = StepState.SETTLED
        self._reserved -= hold
        self._settled += actual
        self._record("settle", step_id, actual)
        if remainder:
            self._released += remainder
            self._record("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the hold for ``step_id`` without a charge; return the amount released."""
        hold = self._open_hold(step_id, "release")
        self._states[step_id] = StepState.RELEASED
        self._reserved -= hold
        self._released += hold
        self._record("release", step_id, hold)
        return hold

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {state.value}")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance=self.snapshot(),
            )
        )
