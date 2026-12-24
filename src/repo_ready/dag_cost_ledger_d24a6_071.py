"""Exact-Decimal cost ledger for multi-step workflows.

The ledger tracks one workflow budget cap (``workflow_cap_usd``) and, for each
step, a reservation hold taken before the step runs and a settlement recorded
after it finishes. Settling a step charges the actual amount and releases the
remainder of its hold back to the budget (a partial refund).

Model
-----
All money is :class:`decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``. Floats are rejected so no binary rounding error can enter::

    reserved  = sum of holds for steps that are reserved but not settled
    settled   = sum of actual charges for settled steps
    released  = sum of remainders returned by settlements and cancellations
    available = cap - reserved - settled

Invariant: ``reserved + settled <= cap`` at all times.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple, Union

__all__ = [
    "CENT",
    "LedgerError",
    "BudgetExceededError",
    "DuplicateReservationError",
    "UnreservedStepError",
    "InvalidTransitionError",
    "DagCostLedger",
]

CENT = Decimal("0.01")

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class BudgetExceededError(LedgerError):
    """A reservation or settlement would exceed the budget or its hold."""


class DuplicateReservationError(LedgerError):
    """A step was reserved more than once."""


class UnreservedStepError(LedgerError):
    """A step has no reservation on record."""


class InvalidTransitionError(LedgerError):
    """A step is in a state that does not allow the requested action."""


def _to_cents(value: Any, name: str) -> Decimal:
    """Convert ``value`` to a non-negative-checked Decimal rounded to cents."""
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, (int, str)):
        try:
            amount = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f"{name} is not a decimal number: {value!r}") from exc
    else:
        raise TypeError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise ValueError(f"{name} is too large") from exc


def _require_non_negative(amount: Decimal, name: str) -> Decimal:
    if amount < 0:
        raise ValueError(f"{name} must not be negative: {amount}")
    return amount


class DagCostLedger:
    """Budget ledger with per-step reservation holds and settlements."""

    def __init__(self, workflow_cap_usd: AmountInput) -> None:
        self._cap = _require_non_negative(
            _to_cents(workflow_cap_usd, "workflow_cap_usd"), "workflow_cap_usd"
        )
        # step -> {"state": "reserved" | "settled" | "cancelled", "hold", "charge"}
        self._steps: Dict[str, Dict[str, Any]] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def reserved(self) -> Decimal:
        return self._reserved

    @property
    def settled(self) -> Decimal:
        return self._settled

    @property
    def released(self) -> Decimal:
        return self._released

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def _check_step(self, step: Any) -> str:
        if not isinstance(step, str) or not step.strip():
            raise ValueError("step must be a non-empty string")
        return step

    def _log(self, action: str, step: str, amount: Decimal) -> None:
        self._audit.append(
            {
                "seq": len(self._audit) + 1,
                "action": action,
                "step": step,
                "amount": str(amount),
            }
        )

    # ------------------------------------------------------------------
    # transitions
    # ------------------------------------------------------------------
    def reserve(self, step: str, amount: AmountInput) -> Decimal:
        """Place a hold of ``amount`` for ``step``. Returns the cent-rounded hold."""
        step = self._check_step(step)
        hold = _require_non_negative(_to_cents(amount, "amount"), "amount")
        if step in self._steps:
            raise DuplicateReservationError(f"step already reserved: {step}")
        if self._reserved + self._settled + hold > self._cap:
            raise BudgetExceededError(
                f"reserving {hold} for {step} exceeds cap {self._cap} "
                f"(reserved {self._reserved}, settled {self._settled})"
            )
        self._steps[step] = {"state": "reserved", "hold": hold, "charge": None}
        self._reserved += hold
        self._log("reserve", step, hold)
        return hold

    def settle(self, step: str, actual: AmountInput) -> Tuple[Decimal, Decimal]:
        """Charge ``actual`` against the hold for ``step``.

        The unused part of the hold is released. Returns ``(charge, refund)``.
        """
        step = self._check_step(step)
        charge = _require_non_negative(_to_cents(actual, "actual"), "actual")
        record = self._steps.get(step)
        if record is None:
            raise UnreservedStepError(f"step has no reservation: {step}")
        if record["state"] != "reserved":
            raise InvalidTransitionError(
                f"cannot settle step {step} in state {record['state']}"
            )
        hold = record["hold"]
        if charge > hold:
            raise BudgetExceededError(f"charge {charge} exceeds hold {hold} for {step}")
        refund = hold - charge
        self._reserved -= hold
        self._settled += charge
        self._released += refund
        record.update(state="settled", charge=charge)
        self._log("settle", step, charge)
        if refund:
            self._log("release", step, refund)
        return charge, refund

    def cancel(self, step: str) -> Decimal:
        """Release the whole hold for ``step`` without charging. Returns the amount released."""
        step = self._check_step(step)
        record = self._steps.get(step)
        if record is None:
            raise UnreservedStepError(f"step has no reservation: {step}")
        if record["state"] != "reserved":
            raise InvalidTransitionError(
                f"cannot cancel step {step} in state {record['state']}"
            )
        hold = record["hold"]
        self._reserved -= hold
        self._released += hold
        record["state"] = "cancelled"
        self._log("cancel", step, hold)
        return hold

    # ------------------------------------------------------------------
    # reporting
    # ------------------------------------------------------------------
    def snapshot(self) -> Dict[str, str]:
        """Deterministic balances as fixed-scale strings, in a fixed key order."""
        return {
            "cap": str(self._cap),
            "reserved": str(self._reserved),
            "settled": str(self._settled),
            "released": str(self._released),
            "available": str(self.available),
        }

    def audit_log(self) -> List[Dict[str, Any]]:
        """Ordered copy of the audit entries (``seq`` starts at 1)."""
        return [dict(entry) for entry in self._audit]

    def step_state(self, step: str) -> Optional[str]:
        """Return the state of ``step`` or ``None`` if it was never reserved."""
        record = self._steps.get(step)
        return None if record is None else record["state"]
