"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget.  Each step reserves
a hold against the budget, and later either settles (charges) or releases the
hold.

Model
-----
``cap``       workflow budget ceiling (``workflow_cap_usd``)
``reserved``  sum of holds on steps that are still open
``settled``   sum of actual charges on settled steps
``available`` ``cap - reserved - settled``; never negative

Rules
-----
* A reservation is refused when it would push ``reserved + settled`` past the
  cap.
* Settling a step with a charge at or below its hold releases the remainder
  (a partial refund).
* Settling a step with a charge above its hold is accepted only when the
  excess fits in the free budget (``available``).  The excess is counted
  separately so the reconciliation identity holds::

      holds + excess = settled + released + still_on_hold

* Releasing a step returns its whole hold.
* Each step is reserved at most once.  Only an open step can be settled or
  released.

Amounts
-------
Amounts accept ``Decimal``, ``int`` or numeric ``str``.  ``float`` is rejected.
The sign is checked on the raw value before any rounding, so a value such as
``-0.004`` is refused even though it would round to ``0.00``.  Accepted
amounts are rounded half-up to cents.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Literal

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "Reconciliation",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

StepState = Literal["open", "settled", "released"]


class LedgerError(ValueError):
    """Base class for ledger refusals."""


class OverBudgetError(LedgerError):
    """A reservation or charge would exceed the workflow cap."""


class InvalidTransitionError(LedgerError):
    """A step operation is not valid for the step's current state."""


def _to_amount(name: str, value: object) -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    # Check the sign on the raw value, before rounding to cents.
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balance of the workflow budget at one point in time."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ledger event.  ``seq`` is 1-based and increases by one per entry."""

    seq: int
    event: Literal["cap", "reserve", "settle", "release"]
    step_id: str | None
    amount: Decimal
    detail: str


@dataclass(frozen=True)
class Reconciliation:
    """Totals used to check the holds/excess identity."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    still_on_hold: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.still_on_hold


@dataclass
class _Step:
    hold: Decimal
    state: StepState = "open"
    charge: Decimal = _ZERO
    excess: Decimal = _ZERO


class WorkflowCostLedger:
    """Budget ledger for one workflow.  All arithmetic uses ``Decimal``."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_amount("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._released = _ZERO
        self._log: list[AuditEntry] = []
        self._record("cap", None, self._cap, "workflow cap set")

    # -- internal helpers -------------------------------------------------

    def _record(self, event: str, step_id: str | None, amount: Decimal, detail: str) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                event=event,  # type: ignore[arg-type]
                step_id=step_id,
                amount=amount,
                detail=detail,
            )
        )

    def _reserved(self) -> Decimal:
        return sum(
            (s.hold for s in self._steps.values() if s.state == "open"),
            _ZERO,
        )

    def _settled(self) -> Decimal:
        return sum(
            (s.charge for s in self._steps.values() if s.state == "settled"),
            _ZERO,
        )

    def _available(self) -> Decimal:
        return self._cap - self._reserved() - self._settled()

    @staticmethod
    def _check_step_id(step_id: object) -> str:
        if not isinstance(step_id, str) or not step_id:
            raise ValueError("step_id must be a non-empty str")
        return step_id

    def _open_step(self, step_id: str, operation: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"{operation}: step {step_id!r} has no reservation")
        if step.state != "open":
            raise InvalidTransitionError(
                f"{operation}: step {step_id!r} is already {step.state}"
            )
        return step

    # -- public API -------------------------------------------------------

    @property
    def cap(self) -> Decimal:
        return self._cap

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``.  Refused when it exceeds the free budget."""
        step_id = self._check_step_id(step_id)
        hold = _to_amount("amount", amount)
        if step_id in self._steps:
            raise InvalidTransitionError(f"reserve: step {step_id!r} is already reserved")
        if hold > self._available():
            raise OverBudgetError(
                f"reserve: hold {hold} for step {step_id!r} exceeds available {self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._record("reserve", step_id, hold, "hold placed")
        return self.snapshot()

    def settle(self, step_id: str, charge: object) -> BalanceSnapshot:
        """Charge the actual cost of an open step and release any remainder of its hold.

        A charge above the hold is accepted only if the excess fits in the
        free budget; the excess is then counted in the reconciliation.
        """
        step_id = self._check_step_id(step_id)
        actual = _to_amount("charge", charge)
        step = self._open_step(step_id, "settle")
        if actual <= step.hold:
            remainder = step.hold - actual
            step.excess = _ZERO
            self._released += remainder
            detail = f"charged {actual}, released {remainder}"
        else:
            excess = actual - step.hold
            # Available budget before this settlement includes this step's hold.
            if excess > self._available():
                raise OverBudgetError(
                    f"settle: charge {actual} for step {step_id!r} exceeds hold {step.hold} "
                    f"by {excess}, more than available {self._available()}"
                )
            step.excess = excess
            detail = f"charged {actual}, excess {excess} over hold {step.hold}"
        step.charge = actual
        step.state = "settled"
        self._record("settle", step_id, actual, detail)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Return the whole hold of an open step without a charge."""
        step_id = self._check_step_id(step_id)
        step = self._open_step(step_id, "release")
        self._released += step.hold
        step.state = "released"
        self._record("release", step_id, step.hold, "hold released")
        return self.snapshot()

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved(),
            settled=self._settled(),
            available=self._available(),
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reconcile(self) -> Reconciliation:
        """Return the identity totals.  Raise ``LedgerError`` if they do not balance."""
        holds = sum((s.hold for s in self._steps.values()), _ZERO)
        excess = sum((s.excess for s in self._steps.values()), _ZERO)
        result = Reconciliation(
            holds=holds,
            excess=excess,
            settled=self._settled(),
            released=self._released,
            still_on_hold=self._reserved(),
        )
        if not result.balanced:
            raise LedgerError(f"ledger does not reconcile: {result}")
        return result
