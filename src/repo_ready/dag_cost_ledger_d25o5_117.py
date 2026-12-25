"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation.

Amounts are Decimals (ints and strings accepted, floats rejected) rounded
half-up to cents.  Steps are reserved, then settled with an actual charge no
larger than the hold; the unused remainder is released.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts, over-commitment or invalid transitions."""


def _money(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name} must be a Decimal, int or str, not {type(value).__name__}")
    try:
        d = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, TypeError, ValueError):
        raise LedgerError(f"{name} is not a valid amount: {value!r}") from None
    if not d.is_finite():
        raise LedgerError(f"{name} must be finite")
    if d < 0:
        raise LedgerError(f"{name} must not be negative")
    return d.quantize(CENT, rounding=ROUND_HALF_UP)


class CostLedger:
    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}  # open reservations
        self._settled_steps: dict[str, Decimal] = {}
        self._released = Decimal("0.00")
        self._log: list[dict[str, Any]] = []

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    @property
    def settled(self) -> Decimal:
        return sum(self._settled_steps.values(), Decimal("0.00"))

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self.settled

    def _record(self, action: str, step: str, **amounts: Decimal) -> None:
        entry: dict[str, Any] = {"seq": len(self._log) + 1, "action": action, "step": step}
        entry.update({k: str(v) for k, v in amounts.items()})
        self._log.append(entry)

    @staticmethod
    def _check_step(step: Any) -> None:
        if not isinstance(step, str) or not step:
            raise LedgerError("step id must be a non-empty string")

    def reserve(self, step: str, amount_usd: Any) -> Decimal:
        self._check_step(step)
        amount = _money(amount_usd, "amount_usd")
        if step in self._holds or step in self._settled_steps:
            raise LedgerError(f"step already reserved: {step}")
        if amount > self.available:
            raise LedgerError(
                f"reservation of {amount} for {step} exceeds available {self.available}"
            )
        self._holds[step] = amount
        self._record("reserve", step, amount=amount)
        return amount

    def settle(self, step: str, actual_usd: Any) -> Decimal:
        """Settle a step; returns the released remainder."""
        self._check_step(step)
        actual = _money(actual_usd, "actual_usd")
        if step in self._settled_steps:
            raise LedgerError(f"step already settled: {step}")
        if step not in self._holds:
            raise LedgerError(f"step not reserved: {step}")
        hold = self._holds[step]
        if actual > hold:
            raise LedgerError(f"actual {actual} exceeds hold {hold} for {step}")
        del self._holds[step]
        self._settled_steps[step] = actual
        released = hold - actual
        self._released += released
        self._record("settle", step, actual=actual, released=released)
        return released

    def release(self, step: str) -> Decimal:
        """Cancel an open hold entirely; returns the released amount."""
        self._check_step(step)
        if step not in self._holds:
            raise LedgerError(f"step not reserved: {step}")
        hold = self._holds.pop(step)
        self._released += hold
        self._record("release", step, released=hold)
        return hold

    def snapshot(self) -> dict[str, str]:
        return {
            "cap": str(self._cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }

    @property
    def released(self) -> Decimal:
        return self._released

    def audit_log(self) -> list[dict[str, Any]]:
        return [dict(e) for e in self._log]
