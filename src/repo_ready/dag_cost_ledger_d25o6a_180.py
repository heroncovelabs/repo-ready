"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a workflow budget cap.  Each step first
places a *hold* (reservation) for its expected cost, then is either *settled*
with its actual charge or *released* without being charged.

Model
-----
Let ``cap`` be the workflow budget, and for the ledger::

    settled   = sum of actual charges of settled steps
    reserved  = sum of holds of steps that are still open
    available = cap - settled - reserved

Rules
-----
* ``reserve(step, amount)`` is refused when ``amount > available``.
* ``settle(step, actual)`` with ``actual <= hold`` charges ``actual`` and
  releases the remainder ``hold - actual`` (a partial refund).
* ``settle(step, actual)`` with ``actual > hold`` is accepted only when the
  excess ``actual - hold`` fits in the free budget (``available`` after the
  hold is removed); otherwise it is refused.  Accepted excess is recorded.
* ``release(step)`` drops an open hold without charging anything.

Reconciliation invariant (checked by :meth:`WorkflowCostLedger.reconcile`)::

    holds + excess = settled + released + still_on_hold

where ``holds`` is the total of every hold ever placed and ``excess`` is the
total overrun accepted on settlement.

Amounts must be ``Decimal`` or ``int`` (floats and strings are rejected),
finite and non-negative, and are rounded half-up to whole cents on entry.
Refused operations leave the ledger and the audit log unchanged.  Only the
Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "LedgerError",
    "ReconciliationReport",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised for invalid amounts or invalid state transitions."""


class BudgetExceededError(LedgerError):
    """Raised when an operation would commit more than the workflow cap."""


def _to_cents(value: object, name: str) -> Decimal:
    """Validate a money amount and round it half-up to whole cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise LedgerError(f"{name} must be a Decimal or int, got {type(value).__name__}")
    amount = Decimal(value)
    if not amount.is_finite():
        raise LedgerError(f"{name} must be finite")
    if amount < 0:
        raise LedgerError(f"{name} must not be negative")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError("step_id must be a non-empty string")
    return step_id


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balance of the workflow, all values in cents."""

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
    """One accepted ledger operation, in the order it was applied."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


@dataclass(frozen=True)
class ReconciliationReport:
    """Totals used to verify ``holds + excess = settled + released + on_hold``."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    on_hold: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.on_hold


@dataclass
class _Step:
    hold: Decimal
    state: str = "reserved"  # "reserved" | "settled" | "released"


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow.  See the module docstring for rules."""

    workflow_cap_usd: Decimal
    _steps: dict[str, _Step] = field(default_factory=dict, init=False, repr=False)
    _audit: list[AuditEntry] = field(default_factory=list, init=False, repr=False)
    _holds_total: Decimal = field(default=_ZERO, init=False, repr=False)
    _excess_total: Decimal = field(default=_ZERO, init=False, repr=False)
    _settled: Decimal = field(default=_ZERO, init=False, repr=False)
    _released: Decimal = field(default=_ZERO, init=False, repr=False)

    def __post_init__(self) -> None:
        self.workflow_cap_usd = _to_cents(self.workflow_cap_usd, "workflow_cap_usd")

    # -- queries -----------------------------------------------------------

    def _reserved(self) -> Decimal:
        total = _ZERO
        for step in self._steps.values():
            if step.state == "reserved":
                total += step.hold
        return total

    def snapshot(self) -> BalanceSnapshot:
        reserved = self._reserved()
        return BalanceSnapshot(
            cap=self.workflow_cap_usd,
            reserved=reserved,
            settled=self._settled,
            available=self.workflow_cap_usd - self._settled - reserved,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def reconcile(self) -> ReconciliationReport:
        return ReconciliationReport(
            holds=self._holds_total,
            excess=self._excess_total,
            settled=self._settled,
            released=self._released,
            on_hold=self._reserved(),
        )

    # -- transitions -------------------------------------------------------

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                snapshot=self.snapshot(),
            )
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for a new step."""
        step_id = _check_step_id(step_id)
        hold = _to_cents(amount, "amount")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise BudgetExceededError(
                f"hold {hold} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._holds_total += hold
        self._record("reserve", step_id, hold)
        return self.snapshot()

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge the actual cost of a reserved step and release any remainder."""
        step_id = _check_step_id(step_id)
        charge = _to_cents(actual, "actual")
        step = self._open_step(step_id, "settle")
        if charge > step.hold:
            excess = charge - step.hold
            free = self.snapshot().available  # uncommitted budget left for the overrun
            if excess > free:
                raise BudgetExceededError(
                    f"overrun {excess} for step {step_id!r} exceeds free budget {free}"
                )
            self._excess_total += excess
            released = _ZERO
        else:
            released = step.hold - charge
            self._released += released
        self._settled += charge
        step.state = "settled"
        self._record("settle", step_id, charge)
        if released:
            self._record("release_remainder", step_id, released)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Drop an open hold without charging the step."""
        step_id = _check_step_id(step_id)
        step = self._open_step(step_id, "release")
        step.state = "released"
        self._released += step.hold
        self._record("release", step_id, step.hold)
        return self.snapshot()

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != "reserved":
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step
