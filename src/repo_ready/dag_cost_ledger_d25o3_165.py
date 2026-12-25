"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, List

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base error for ledger violations."""


class OverBudgetError(LedgerError):
    """Raised when a reservation or charge would exceed its limit."""


class InvalidTransitionError(LedgerError):
    """Raised for duplicate, unknown, or already-settled steps."""


def to_cents(value) -> Decimal:
    """Convert to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (float, bool)):
        raise LedgerError("amounts must be Decimal, int or str, not float/bool")
    try:
        amount = Decimal(value)
    except Exception as exc:
        raise LedgerError(f"invalid amount: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError("amount must be finite")
    if amount < 0:
        raise LedgerError("amount must not be negative")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Snapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> Dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


class CostLedger:
    def __init__(self, workflow_cap_usd) -> None:
        self.cap = to_cents(workflow_cap_usd)
        self._holds: Dict[str, Decimal] = {}
        self._settled_steps: Dict[str, Decimal] = {}
        self._released: Decimal = ZERO
        self._log: List[dict] = []

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), ZERO)

    @property
    def settled(self) -> Decimal:
        return sum(self._settled_steps.values(), ZERO)

    @property
    def released(self) -> Decimal:
        return self._released

    @property
    def available(self) -> Decimal:
        return self.cap - self.reserved - self.settled

    def snapshot(self) -> Snapshot:
        return Snapshot(self.cap, self.reserved, self.settled, self.available)

    def audit_log(self) -> List[dict]:
        return [dict(e) for e in self._log]

    def _record(self, action: str, step_id: str, amount: Decimal, **extra) -> None:
        entry = dict(
            seq=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=str(amount),
        )
        entry.update((k, str(v)) for k, v in extra.items())
        entry["snapshot"] = self.snapshot().as_dict()
        self._log.append(entry)

    @staticmethod
    def _check_step(step_id) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")

    def reserve(self, step_id: str, amount) -> Decimal:
        self._check_step(step_id)
        hold = to_cents(amount)
        if step_id in self._holds or step_id in self._settled_steps:
            raise InvalidTransitionError(f"step already reserved: {step_id}")
        if hold > self.available:
            raise OverBudgetError(
                f"reservation {hold} exceeds available {self.available}"
            )
        self._holds[step_id] = hold
        self._record("reserve", step_id, hold)
        return hold

    def settle(self, step_id: str, actual) -> Decimal:
        """Settle a held step; returns the released remainder."""
        self._check_step(step_id)
        charge = to_cents(actual)
        if step_id not in self._holds:
            raise InvalidTransitionError(f"step not reserved: {step_id}")
        hold = self._holds[step_id]
        if charge > hold:
            raise OverBudgetError(
                f"actual {charge} exceeds reservation {hold} for {step_id}"
            )
        del self._holds[step_id]
        self._settled_steps[step_id] = charge
        remainder = hold - charge
        self._released += remainder
        self._record("settle", step_id, charge, released=remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel a hold entirely."""
        self._check_step(step_id)
        if step_id not in self._holds:
            raise InvalidTransitionError(f"step not reserved: {step_id}")
        hold = self._holds.pop(step_id)
        self._released += hold
        self._record("release", step_id, hold)
        return hold
