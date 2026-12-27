"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget:

* ``workflow_cap_usd`` - the cap the workflow may never commit beyond.
* per-step reservation **holds** placed before a step runs (:meth:`reserve`).
* **settled** charges - the actual cost of a step (:meth:`settle`).
* **released** remainders - hold money handed back, either as a partial
  refund on settlement or as a full release of an unused hold
  (:meth:`release`).

Rules
-----
* All arithmetic uses :class:`decimal.Decimal`.  Floats are rejected.
* The sign of every amount is checked on the value as given, *before*
  rounding.  Amounts are then rounded half-up to whole cents.  (Rounding
  first would turn ``-0.004`` into ``0.00`` and let a negative amount pass.)
* ``reserved + settled`` never exceeds the cap.  A reservation that would
  exceed the cap is refused.
* Settling a step with an actual charge **above its hold** is accepted only
  when the free budget covers the excess (``actual - hold <= available``).
  Otherwise it is refused and nothing changes.  The excess is counted as
  settled spend.
* Settling below or exactly at the hold settles ``actual`` and releases the
  remainder ``hold - actual``.

Reconciliation
--------------
Every ledger keeps running totals of holds placed, excess accepted, settled
spend and released money.  :meth:`reconcile` checks::

    holds_placed + excess == settled + released + still_on_hold

and that ``reserved + settled <= cap``.

Audit log
---------
Every applied operation appends one :class:`AuditEntry` with a sequence
number starting at 1.  Refused operations raise and are not logged.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal, InvalidOperation
from enum import Enum
from typing import Any, Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "DuplicateReservationError",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "ReconciliationError",
    "StepState",
    "UnknownStepError",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")
_CONTEXT = Context(prec=60)

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError):
    """An amount is not a finite, non-negative exact decimal value."""


class DuplicateReservationError(LedgerError):
    """A step already has a reservation (in any state)."""


class UnknownStepError(LedgerError):
    """The step was never reserved."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that allows the requested operation."""


class BudgetExceededError(LedgerError):
    """The operation would commit more than the workflow cap allows."""


class ReconciliationError(LedgerError):
    """The ledger totals do not balance."""


class StepState(str, Enum):
    OPEN = "open"
    SETTLED = "settled"
    RELEASED = "released"


@dataclass
class _Step:
    step_id: str
    hold: Decimal
    state: StepState = StepState.OPEN
    actual: Decimal | None = None
    released: Decimal = Decimal("0.00")
    excess: Decimal = Decimal("0.00")


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balance figures in whole cents; all values are :class:`Decimal`."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap_usd": str(self.cap_usd),
            "reserved_usd": str(self.reserved_usd),
            "settled_usd": str(self.settled_usd),
            "available_usd": str(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount_usd: Decimal
    excess_usd: Decimal
    released_usd: Decimal
    balance: BalanceSnapshot

    def as_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount_usd": str(self.amount_usd),
            "excess_usd": str(self.excess_usd),
            "released_usd": str(self.released_usd),
            "balance": self.balance.as_dict(),
        }


def _to_cents(value: Any, name: str) -> Decimal:
    """Validate the sign on the raw value, then round half-up to cents."""
    if isinstance(value, bool) or isinstance(value, float):
        raise InvalidAmountError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        raw = value
    elif isinstance(value, int):
        raw = Decimal(value)
    elif isinstance(value, str):
        try:
            raw = Decimal(value.strip())
        except InvalidOperation as exc:
            raise InvalidAmountError(f"{name} is not a decimal number: {value!r}") from exc
    else:
        raise InvalidAmountError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not raw.is_finite():
        raise InvalidAmountError(f"{name} must be finite: {value!r}")
    # Sign check on the unrounded value (before any quantize).
    if raw < 0:
        raise InvalidAmountError(f"{name} must not be negative: {value!r}")
    try:
        return raw.quantize(CENT, rounding=ROUND_HALF_UP, context=_CONTEXT)
    except InvalidOperation as exc:
        raise InvalidAmountError(f"{name} is too large: {value!r}") from exc


class WorkflowCostLedger:
    """Budget ledger for one workflow.  See the module docstring for rules."""

    def __init__(self, workflow_cap_usd: AmountInput) -> None:
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._order: list[str] = []
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._holds_placed = Decimal("0.00")
        self._excess = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    # ----------------------------------------------------------- inspection
    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> StepState:
        return self._require_step(step_id).state

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=self._reserved,
            settled_usd=self._settled,
            available_usd=self._cap - self._reserved - self._settled,
        )

    # ----------------------------------------------------------- operations
    def reserve(self, step_id: str, hold_usd: AmountInput) -> BalanceSnapshot:
        """Place a hold for a new step.  Refused if it would exceed the cap."""
        self._check_step_id(step_id)
        hold = _to_cents(hold_usd, "hold_usd")
        if step_id in self._steps:
            raise DuplicateReservationError(f"step already reserved: {step_id!r}")
        available = self._cap - self._reserved - self._settled
        if hold > available:
            raise BudgetExceededError(
                f"hold {hold} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(step_id=step_id, hold=hold)
        self._order.append(step_id)
        self._reserved += hold
        self._holds_placed += hold
        return self._record("reserve", step_id, hold, Decimal("0.00"), Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: AmountInput) -> BalanceSnapshot:
        """Settle an open step with its actual charge.

        ``actual - hold`` is released when negative (refund).  When positive
        (charge above hold) the excess must fit in the available budget.
        """
        step = self._require_open(step_id)
        actual = _to_cents(actual_usd, "actual_usd")
        excess = actual - step.hold if actual > step.hold else Decimal("0.00")
        released = step.hold - actual if actual < step.hold else Decimal("0.00")
        if excess > 0:
            available = self._cap - self._reserved - self._settled
            if excess > available:
                raise BudgetExceededError(
                    f"charge {actual} for step {step_id!r} exceeds hold {step.hold} "
                    f"by {excess}, but only {available} is free"
                )
        step.state = StepState.SETTLED
        step.actual = actual
        step.released = released
        step.excess = excess
        self._reserved -= step.hold
        self._settled += actual
        self._excess += excess
        self._released += released
        return self._record("settle", step_id, actual, excess, released)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Release the whole hold of an open step without any charge."""
        step = self._require_open(step_id)
        step.state = StepState.RELEASED
        step.released = step.hold
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, step.hold, Decimal("0.00"), step.hold)

    def reconcile(self) -> dict[str, str]:
        """Check the ledger identities and return the totals.

        Raises :class:`ReconciliationError` when they do not hold.
        """
        on_hold = sum(
            (s.hold for s in self._steps.values() if s.state is StepState.OPEN),
            Decimal("0.00"),
        )
        left = self._holds_placed + self._excess
        right = self._settled + self._released + on_hold
        if left != right:
            raise ReconciliationError(
                f"holds+excess {left} != settled+released+on_hold {right}"
            )
        if self._reserved != on_hold:
            raise ReconciliationError(
                f"reserved {self._reserved} != open holds {on_hold}"
            )
        if self._reserved + self._settled > self._cap:
            raise ReconciliationError("reserved + settled exceeds workflow cap")
        return {
            "holds_placed_usd": str(self._holds_placed),
            "excess_usd": str(self._excess),
            "settled_usd": str(self._settled),
            "released_usd": str(self._released),
            "on_hold_usd": str(on_hold),
        }

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")

    def _require_step(self, step_id: str) -> _Step:
        self._check_step_id(step_id)
        step = self._steps.get(step_id)
        if step is None:
            raise UnknownStepError(f"step was never reserved: {step_id!r}")
        return step

    def _require_open(self, step_id: str) -> _Step:
        step = self._require_step(step_id)
        if step.state is not StepState.OPEN:
            raise InvalidTransitionError(
                f"step {step_id!r} is {step.state.value}, not open"
            )
        return step

    def _record(
        self,
        action: str,
        step_id: str,
        amount: Decimal,
        excess: Decimal,
        released: Decimal,
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount_usd=amount,
                excess_usd=excess,
                released_usd=released,
                balance=balance,
            )
        )
        return balance
