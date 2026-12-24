"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget cap in USD.  Each
step first reserves a hold (its worst-case cost).  When the step finishes it
settles with the actual charge; any remainder of the hold is released back to
the budget.  A hold can also be released without a charge.

Balances::

    reserved  = sum of holds that are still open (reserved, not yet settled)
    settled   = sum of actual charges for settled steps
    available = cap - reserved - settled

All money is :class:`decimal.Decimal`, quantized to cents with
ROUND_HALF_UP.  Floats are rejected.  Only the standard library is used.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

__all__ = [
    "CENT",
    "DuplicateReservationError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "UnreservedStepError",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for ledger rule violations."""


class OverBudgetError(LedgerError):
    """A reservation or settlement would exceed the workflow budget."""


class DuplicateReservationError(LedgerError):
    """A step already has a reservation (in any state)."""


class UnreservedStepError(LedgerError):
    """A step has no reservation to settle or release."""


class InvalidTransitionError(LedgerError):
    """A step is not in a state that allows the requested operation."""


def _to_cents(value: Any, name: str) -> Decimal:
    """Convert ``value`` to a non-negative Decimal quantized to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(
            f"{name} must be a Decimal, int or str, not {type(value).__name__}"
        )
    try:
        amount = Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from exc
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite")
    if amount < 0:
        raise ValueError(f"{name} must not be negative: {amount}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise ValueError(f"{name} is too large: {amount}") from exc


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds and audit log."""

    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, dict[str, Any]] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _check_step_id(step_id: Any) -> None:
        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError("step_id must be a non-empty string")

    def _open_hold(self, step_id: str, action: str) -> dict[str, Any]:
        if step_id not in self._holds:
            raise UnreservedStepError(f"cannot {action} unreserved step {step_id!r}")
        hold = self._holds[step_id]
        if hold["status"] != "reserved":
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: already {hold['status']}"
            )
        return hold

    def _record(self, event: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            {
                "seq": len(self._log) + 1,
                "event": event,
                "step_id": step_id,
                "amount_usd": str(amount),
            }
        )

    # --------------------------------------------------------------- operations
    def reserve(self, step_id: str, amount: Any) -> Decimal:
        """Hold ``amount`` for ``step_id``. Refuses to exceed the cap."""
        self._check_step_id(step_id)
        hold_amount = _to_cents(amount, "amount")
        if step_id in self._holds:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        if self._reserved + self._settled + hold_amount > self._cap:
            raise OverBudgetError(
                f"reserving {hold_amount} for step {step_id!r} exceeds cap {self._cap}"
            )
        self._holds[step_id] = {
            "amount": hold_amount,
            "status": "reserved",
            "charged": _ZERO,
        }
        self._reserved += hold_amount
        self._record("reserve", step_id, hold_amount)
        return hold_amount

    def settle(self, step_id: str, actual: Any) -> dict[str, Any]:
        """Settle a reserved step with its actual charge.

        Any unused part of the hold is released back to the budget.  Returns
        a dict with ``reserved``, ``charged`` and ``released`` amounts.
        """
        self._check_step_id(step_id)
        hold = self._open_hold(step_id, "settle")
        charge = _to_cents(actual, "actual")
        if charge > hold["amount"]:
            raise OverBudgetError(
                f"actual {charge} exceeds reservation {hold['amount']} "
                f"for step {step_id!r}"
            )
        held = hold["amount"]
        remainder = held - charge
        self._reserved -= held
        self._settled += charge
        hold["status"] = "settled"
        hold["charged"] = charge
        self._record("settle", step_id, charge)
        if remainder > 0:
            self._record("release_remainder", step_id, remainder)
        return {"reserved": held, "charged": charge, "released": remainder}

    def release(self, step_id: str) -> Decimal:
        """Release an open hold without charging. Returns the released amount."""
        self._check_step_id(step_id)
        hold = self._open_hold(step_id, "release")
        amount = hold["amount"]
        self._reserved -= amount
        hold["status"] = "released"
        self._record("release", step_id, amount)
        return amount

    # ------------------------------------------------------------------ queries
    def snapshot(self) -> dict[str, Decimal]:
        """Return the current balances, all quantized to cents."""
        return {
            "cap_usd": self._cap,
            "reserved_usd": self._reserved,
            "settled_usd": self._settled,
            "available_usd": self._cap - self._reserved - self._settled,
        }

    @property
    def audit_log(self) -> list[dict[str, Any]]:
        """Ordered copy of the audit entries (oldest first)."""
        return [dict(entry) for entry in self._log]
