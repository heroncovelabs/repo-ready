"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then either *settles* an actual charge (the unused part of the hold is
released back to the budget) or *releases* the whole hold.

All money is :class:`~decimal.Decimal` quantized to whole cents with
``ROUND_HALF_UP``; floats are rejected so binary rounding never enters the
ledger.  Every successful operation appends an :class:`AuditEntry` carrying a
monotonically increasing sequence number and the resulting balance snapshot.
Failed operations raise :class:`LedgerError` and leave the ledger unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised when a ledger operation is invalid or would exceed the cap."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


def to_cents(amount: Decimal | int | str) -> Decimal:
    """Convert ``amount`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(amount, (float, bool)) or not isinstance(amount, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(amount).__name__}")
    try:
        value = Decimal(amount)
    except InvalidOperation as exc:
        raise LedgerError(f"invalid amount: {amount!r}") from exc
    if not value.is_finite():
        raise LedgerError(f"amount must be finite: {amount!r}")
    if value < 0:
        raise LedgerError(f"amount must not be negative: {amount!r}")
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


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
    seq: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: StepState = StepState.RESERVED
    settled: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents(amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        step = self._require_reserved(step_id, "settle")
        charge = to_cents(actual)
        if charge > step.hold:
            raise LedgerError(
                f"settlement {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        step.state = StepState.SETTLED
        step.settled = charge
        step.released = step.hold - charge
        return self._record("settle", step_id, charge)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's reservation, returning the full hold to the budget."""
        step = self._require_reserved(step_id, "release")
        step.state = StepState.RELEASED
        step.released = step.hold
        return self._record("release", step_id, step.hold)

    def step_state(self, step_id: str) -> StepState:
        if step_id not in self._steps:
            raise LedgerError(f"unknown step {step_id!r}")
        return self._steps[step_id].state

    def snapshot(self) -> BalanceSnapshot:
        zero = Decimal("0.00")
        reserved = sum(
            (s.hold for s in self._steps.values() if s.state is StepState.RESERVED), zero
        )
        settled = sum((s.settled for s in self._steps.values()), zero)
        released = sum((s.released for s in self._steps.values()), zero)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            released=released,
            available=self._cap - reserved - settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {step.state.value}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snap = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                snapshot=snap,
            )
        )
        return snap
