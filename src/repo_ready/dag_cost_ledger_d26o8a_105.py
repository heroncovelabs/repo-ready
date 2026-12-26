"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Model
-----
A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it *reserves* a hold against the cap; when it finishes the hold is *settled*
with the actual charge and any unused remainder is released back to the
available balance.  A hold may also be *released* outright when a step is
cancelled.  Each step moves through exactly one of::

    reserved -> settled
    reserved -> released

The ledger never lets ``reserved + settled`` exceed the cap::

    available = cap - reserved - settled

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` carrying a :class:`BalanceSnapshot`
taken immediately afterwards.  Failed operations leave the ledger unchanged.
Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepRecord",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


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
    available: Decimal

    def as_dict(self) -> dict[str, str]:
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


@dataclass(frozen=True)
class StepRecord:
    step_id: str
    hold: Decimal
    state: str
    settled: Decimal = _ZERO
    released: Decimal = _ZERO


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, StepRecord] = {}
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    @property
    def total_released(self) -> Decimal:
        return sum((step.released for step in self._steps.values()), _ZERO)

    def step(self, step_id: str) -> StepRecord:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(
            (step.hold for step in self._steps.values() if step.state == RESERVED), _ZERO
        )
        settled = sum((step.settled for step in self._steps.values()), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for ``step_id``."""
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = StepRecord(step_id=step_id, hold=amount, state=RESERVED)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the step's hold and release the remainder."""
        actual = _to_cents("actual_usd", actual_usd)
        record = self._open_step(step_id)
        if actual > record.hold:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {record.hold}"
            )
        remainder = record.hold - actual
        self._steps[step_id] = StepRecord(
            step_id=step_id, hold=record.hold, state=SETTLED, settled=actual, released=remainder
        )
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without charging anything."""
        record = self._open_step(step_id)
        self._steps[step_id] = StepRecord(
            step_id=step_id, hold=record.hold, state=RELEASED, released=record.hold
        )
        return self._record("release", step_id, _ZERO, record.hold)

    def _open_step(self, step_id: str) -> StepRecord:
        record = self.step(step_id)
        if record.state != RESERVED:
            raise LedgerError(f"step {step_id!r} is already {record.state}")
        return record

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
