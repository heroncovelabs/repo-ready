"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Before a step runs, :meth:`~WorkflowCostLedger.reserve`
places a hold for its estimated cost; when the step finishes,
:meth:`~WorkflowCostLedger.settle` converts the hold into the actual charge and
releases any unspent remainder back to the budget.  A step that never runs can
be cancelled with :meth:`~WorkflowCostLedger.release`.

All amounts are :class:`~decimal.Decimal` values quantized to whole cents with
``ROUND_HALF_UP``; floats are rejected so binary rounding error can never enter
the ledger.  Every successful operation appends an :class:`AuditEntry`, and
:meth:`~WorkflowCostLedger.snapshot` returns a deterministic
:class:`BalanceSnapshot`.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

Amount = Decimal | int | str


class CostLedgerError(ValueError):
    """Raised for invalid amounts, over-budget requests or bad transitions."""


class StepState(Enum):
    HELD = "held"
    SETTLED = "settled"
    RELEASED = "released"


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
    """One ledger event; ``seq`` starts at 1 and increases by one per entry."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


@dataclass
class _Step:
    held: Decimal
    state: StepState = StepState.HELD


def to_cents(amount: Amount) -> Decimal:
    """Return ``amount`` as a non-negative Decimal rounded half-up to cents."""
    if isinstance(amount, bool) or not isinstance(amount, (Decimal, int, str)):
        raise CostLedgerError(
            f"amount must be Decimal, int or str, not {type(amount).__name__}"
        )
    try:
        value = Decimal(amount)
    except InvalidOperation:
        raise CostLedgerError(f"invalid amount: {amount!r}") from None
    if not value.is_finite():
        raise CostLedgerError(f"amount must be finite: {amount!r}")
    if value < 0:
        raise CostLedgerError(f"amount must not be negative: {amount!r}")
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Budget ledger tracking per-step holds, settled charges and releases."""

    def __init__(self, workflow_cap_usd: Amount) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = ZERO
        self._settled = ZERO
        self._released = ZERO
        self._audit: list[AuditEntry] = []
        self._record("open", "", self._cap)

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

    def reserve(self, step_id: str, amount: Amount) -> BalanceSnapshot:
        """Hold ``amount`` for ``step_id``; each step may be reserved once."""
        self._check_step_id(step_id)
        hold = to_cents(amount)
        if step_id in self._steps:
            raise CostLedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise CostLedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(held=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: Amount) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        step = self._held_step(step_id, "settle")
        charge = to_cents(actual)
        if charge > step.held:
            raise CostLedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {step.held}"
            )
        remainder = step.held - charge
        step.state = StepState.SETTLED
        self._reserved -= step.held
        self._settled += charge
        snapshot = self._record("settle", step_id, charge)
        if remainder:
            self._released += remainder
            snapshot = self._record("release", step_id, remainder)
        return snapshot

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold, returning the full amount to the budget."""
        step = self._held_step(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.held
        self._released += step.held
        return self._record("release", step_id, step.held)

    def _held_step(self, step_id: str, action: str) -> _Step:
        self._check_step_id(step_id)
        step = self._steps.get(step_id)
        if step is None:
            raise CostLedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state is not StepState.HELD:
            raise CostLedgerError(
                f"cannot {action} step {step_id!r}: already {step.state.value}"
            )
        return step

    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id.strip():
            raise CostLedgerError("step_id must be a non-empty string")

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
