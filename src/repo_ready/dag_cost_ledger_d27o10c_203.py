"""Multi-step workflow cost ledger with reservation holds and reconciliation.

A :class:`WorkflowCostLedger` tracks one workflow budget.  Each step first
reserves a hold against the budget, then is settled with its actual charge
(which releases any remainder of the hold) or released without a charge.

Money model
-----------
All amounts are :class:`decimal.Decimal`; floats and booleans are rejected.
Every amount is checked for sign *before* rounding, so a negative value such
as ``-0.004`` is refused rather than becoming ``-0.00``.  Accepted amounts are
rounded half-up to whole cents.

Rules
-----
* ``reserved`` is the sum of open holds; ``settled`` is the sum of charges;
  ``available = cap - reserved - settled``.
* A reservation must fit in ``available``.
* A charge at or below its hold releases the remainder ``hold - charge``.
* A charge above its hold is accepted only if ``available`` covers the excess
  ``charge - hold``.  The excess is recorded so that reconciliation holds::

      sum(holds) + sum(excess) == sum(settled) + sum(released) + reserved

* Duplicate step ids, settling or releasing an unreserved or already closed
  step, and negative amounts are refused with :class:`LedgerError`.

Every successful operation appends an :class:`AuditEntry` with a sequence
number, so the audit log is ordered and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

__all__ = [
    "AuditAction",
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationReport",
    "StepState",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised when a ledger operation is invalid or refused."""


class OverBudgetError(LedgerError):
    """Raised when an operation would commit more than the workflow cap."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


class AuditAction(str, Enum):
    RESERVE = "reserve"
    SETTLE = "settle"
    RELEASE = "release"


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    sequence: int
    action: AuditAction
    step_id: str
    amount: Decimal
    released: Decimal
    excess: Decimal


@dataclass(frozen=True)
class ReconciliationReport:
    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    reserved: Decimal
    balanced: bool


@dataclass
class _Step:
    hold: Decimal
    state: StepState = StepState.RESERVED
    charge: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")
    excess: Decimal = Decimal("0.00")


def _to_cents(value: object, name: str) -> Decimal:
    """Validate the sign of *value* as given, then round half-up to cents."""
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, (int, str)):
        try:
            amount = Decimal(value)
        except (InvalidOperation, ValueError) as exc:
            raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    else:
        raise TypeError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not amount.is_finite():
        raise LedgerError(f"{name} must be finite")
    if amount < 0:
        raise LedgerError(f"{name} must not be negative: {amount}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _validate_step_id(step_id: object) -> str:
    if not isinstance(step_id, str):
        raise TypeError("step_id must be a str")
    if not step_id.strip():
        raise LedgerError("step_id must not be empty")
    return step_id


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one multi-step workflow."""

    workflow_cap_usd: object
    _cap: Decimal = field(init=False)
    _steps: dict[str, _Step] = field(default_factory=dict, init=False)
    _reserved: Decimal = field(default=Decimal("0.00"), init=False)
    _settled: Decimal = field(default=Decimal("0.00"), init=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._cap = _to_cents(self.workflow_cap_usd, "workflow_cap_usd")

    # -- helpers -----------------------------------------------------------

    def _available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def _record(
        self,
        action: AuditAction,
        step_id: str,
        amount: Decimal,
        released: Decimal,
        excess: Decimal,
    ) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                excess=excess,
            )
        )

    def _open_step(self, step_id: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"step {step_id!r} has no reservation")
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"step {step_id!r} is already {step.state.value}")
        return step

    # -- operations --------------------------------------------------------

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold for *step_id*; refuses duplicates and over-commitment."""
        step_id = _validate_step_id(step_id)
        hold = _to_cents(amount, "amount")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self._available():
            raise OverBudgetError(
                f"hold {hold} for step {step_id!r} exceeds available {self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        self._record(AuditAction.RESERVE, step_id, hold, Decimal("0.00"), Decimal("0.00"))
        return self.snapshot()

    def settle(self, step_id: str, charge: object) -> BalanceSnapshot:
        """Settle a reserved step with its actual charge, releasing the remainder.

        A charge above the hold is accepted only when the free budget covers
        the excess; otherwise :class:`OverBudgetError` is raised.
        """
        step_id = _validate_step_id(step_id)
        amount = _to_cents(charge, "charge")
        step = self._open_step(step_id)
        excess = max(amount - step.hold, Decimal("0.00"))
        if excess > self._available():
            raise OverBudgetError(
                f"charge {amount} for step {step_id!r} exceeds hold {step.hold} "
                f"by {excess}, more than available {self._available()}"
            )
        released = max(step.hold - amount, Decimal("0.00"))
        self._reserved -= step.hold
        self._settled += amount
        step.state = StepState.SETTLED
        step.charge = amount
        step.released = released
        step.excess = excess
        self._record(AuditAction.SETTLE, step_id, amount, released, excess)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Release the whole hold of *step_id* without any charge."""
        step_id = _validate_step_id(step_id)
        step = self._open_step(step_id)
        self._reserved -= step.hold
        step.state = StepState.RELEASED
        step.released = step.hold
        self._record(AuditAction.RELEASE, step_id, step.hold, step.hold, Decimal("0.00"))
        return self.snapshot()

    # -- queries -----------------------------------------------------------

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._available(),
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> StepState:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"step {step_id!r} has no reservation")
        return step.state

    def reconcile(self) -> ReconciliationReport:
        """Recompute totals from per-step records and check the balance identity.

        Raises :class:`LedgerError` if ``holds + excess`` does not equal
        ``settled + released + reserved``.
        """
        holds = sum((s.hold for s in self._steps.values()), Decimal("0.00"))
        excess = sum((s.excess for s in self._steps.values()), Decimal("0.00"))
        settled = sum((s.charge for s in self._steps.values()), Decimal("0.00"))
        released = sum((s.released for s in self._steps.values()), Decimal("0.00"))
        reserved = sum(
            (s.hold for s in self._steps.values() if s.state is StepState.RESERVED),
            Decimal("0.00"),
        )
        balanced = holds + excess == settled + released + reserved
        if not balanced:
            raise LedgerError(
                f"ledger does not reconcile: holds {holds} + excess {excess} != "
                f"settled {settled} + released {released} + reserved {reserved}"
            )
        return ReconciliationReport(
            holds=holds,
            excess=excess,
            settled=settled,
            released=released,
            reserved=reserved,
            balanced=balanced,
        )
