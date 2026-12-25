"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base error for ledger violations."""


class InvalidAmountError(LedgerError):
    """Amount is negative, non-finite or not a Decimal-compatible value."""


class OverBudgetError(LedgerError):
    """Operation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """Operation is not valid for the step's current state."""


def to_cents(value: Any) -> Decimal:
    """Convert to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (float, bool)):
        raise InvalidAmountError("amount must be Decimal, int or str, not float/bool")
    try:
        d = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise InvalidAmountError(f"invalid amount: {value!r}") from exc
    if not d.is_finite():
        raise InvalidAmountError("amount must be finite")
    if d < 0:
        raise InvalidAmountError("amount must not be negative")
    return d.quantize(CENT, rounding=ROUND_HALF_UP)


class CostLedger:
    """Tracks cap, per-step holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, dict[str, Any]] = {}
        self._log: list[dict[str, Any]] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    def _reserved(self) -> Decimal:
        return sum(
            (s["held"] for s in self._steps.values() if s["state"] == "reserved"),
            ZERO,
        )

    def _settled(self) -> Decimal:
        return sum((s["settled"] for s in self._steps.values()), ZERO)

    def available(self) -> Decimal:
        return self._cap - self._reserved() - self._settled()

    def _record(self, action: str, step_id: str, **amounts: Decimal) -> None:
        entry: dict[str, Any] = {
            "seq": len(self._log) + 1,
            "action": action,
            "step_id": step_id,
        }
        entry.update({k: str(v) for k, v in amounts.items()})
        self._log.append(entry)

    @staticmethod
    def _check_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")

    def reserve(self, step_id: str, amount_usd: Any) -> Decimal:
        self._check_id(step_id)
        amount = to_cents(amount_usd)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step already reserved: {step_id}")
        if amount > self.available():
            raise OverBudgetError(
                f"reservation {amount} for {step_id} exceeds available {self.available()}"
            )
        self._steps[step_id] = {
            "state": "reserved",
            "held": amount,
            "settled": ZERO,
            "released": ZERO,
        }
        self._record("reserve", step_id, amount=amount)
        return amount

    def settle(self, step_id: str, actual_usd: Any) -> Decimal:
        """Settle a held step; returns the released remainder."""
        self._check_id(step_id)
        actual = to_cents(actual_usd)
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"step not reserved: {step_id}")
        if step["state"] != "reserved":
            raise InvalidTransitionError(f"step not in reserved state: {step_id}")
        if actual > step["held"]:
            raise OverBudgetError(f"actual {actual} for {step_id} exceeds hold {step['held']}")
        released = step["held"] - actual
        step["state"] = "settled"
        step["settled"] = actual
        step["released"] = released
        self._record("settle", step_id, actual=actual, released=released)
        return released

    def release(self, step_id: str) -> Decimal:
        """Cancel a hold entirely; returns the released amount."""
        self._check_id(step_id)
        step = self._steps.get(step_id)
        if step is None or step["state"] != "reserved":
            raise InvalidTransitionError(f"step has no active reservation: {step_id}")
        released = step["held"]
        step["state"] = "released"
        step["released"] = released
        self._record("release", step_id, released=released)
        return released

    def snapshot(self) -> dict[str, str]:
        reserved = self._reserved()
        settled = self._settled()
        return {
            "cap": str(self._cap),
            "reserved": str(reserved),
            "settled": str(settled),
            "available": str(self._cap - reserved - settled),
        }

    def step_state(self, step_id: str) -> str:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"unknown step: {step_id}")
        return step["state"]

    def audit_log(self) -> list[dict[str, Any]]:
        return [dict(e) for e in self._log]
