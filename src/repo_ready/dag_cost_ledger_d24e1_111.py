"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow-wide budget cap
(``workflow_cap_usd``).  Each step first places a reservation hold; the step is
later settled with its actual charge, and any unused part of the hold is
released back to the available balance.  A hold can also be released in full
without a charge.

All amounts are :class:`~decimal.Decimal` values quantized to whole cents with
``ROUND_HALF_UP``; floats are rejected so binary rounding error can never enter
the ledger.  Every successful operation appends an :class:`AuditEntry` holding
the balance snapshot taken right after it, so the audit log is ordered and
fully reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

CENT = Decimal("0.01")

Amount = Decimal | int | str


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's rules."""


class StepState(Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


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
    seq: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: StepState = StepState.RESERVED


def to_cents(value: Amount) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"invalid amount: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"amount must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Amount) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of hold remainders returned to the available balance."""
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

    def step_state(self, step_id: str) -> StepState:
        if step_id not in self._steps:
            raise LedgerError(f"unknown step: {step_id!r}")
        return self._steps[step_id].state

    def reserve(self, step_id: str, amount: Amount) -> BalanceSnapshot:
        """Place a hold for ``step_id``; each step may be reserved only once."""
        hold = to_cents(amount)
        if step_id in self._steps:
            raise LedgerError(f"step already reserved: {step_id!r}")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: Amount) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = to_cents(actual)
        step = self._open_step(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"charge {charge} for {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = StepState.SETTLED
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        snapshot = self._record("settle", step_id, charge)
        if remainder:
            snapshot = self._record("release", step_id, remainder)
        return snapshot

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without any charge."""
        step = self._open_step(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, step.hold)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step: {step_id!r}")
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {step.state.value}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                snapshot=snapshot,
            )
        )
        return snapshot
