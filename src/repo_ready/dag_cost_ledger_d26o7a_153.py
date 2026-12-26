"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation.

A workflow has a USD cap.  Each step first *reserves* a hold, then *settles*
with the actual charge (the unused remainder is released) or is *released*
entirely.  All arithmetic uses :class:`decimal.Decimal`; amounts are quantized
to whole cents with ROUND_HALF_UP.  ``float`` inputs are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for ledger failures."""


class InvalidAmountError(LedgerError):
    """Amount is negative, non-finite or of an unsupported type."""


class OverBudgetError(LedgerError):
    """Operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """A step already has a reservation."""


class InvalidTransitionError(LedgerError):
    """Step is not in a state that allows the operation."""


def to_cents(value: Any) -> Decimal:
    """Convert ``value`` (Decimal/int/str) to a non-negative cent-rounded Decimal."""
    if isinstance(value, (bool, float)):
        raise InvalidAmountError("amount must be Decimal, int or str, not float/bool")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise InvalidAmountError("amount is not a valid number") from exc
    if not amount.is_finite():
        raise InvalidAmountError("amount must be finite")
    if amount < 0:
        raise InvalidAmountError("amount must not be negative")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Snapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


class CostLedger:
    """Tracks cap, holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: dict[str, Decimal] = {}
        self._released_steps: set[str] = set()
        self._released_total = ZERO
        self._log: list[dict[str, Any]] = []

    @staticmethod
    def _check_step(step_id: Any) -> str:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _record(self, action: str, step_id: str, **amounts: Decimal) -> None:
        entry: dict[str, Any] = {
            "seq": len(self._log) + 1,
            "action": action,
            "step_id": step_id,
        }
        entry.update({k: str(v) for k, v in amounts.items()})
        entry["balance"] = self.snapshot().as_dict()
        self._log.append(entry)

    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), ZERO)

    @property
    def settled(self) -> Decimal:
        return sum(self._settled_steps.values(), ZERO)

    @property
    def released(self) -> Decimal:
        return self._released_total

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self.settled

    def snapshot(self) -> Snapshot:
        return Snapshot(self._cap, self.reserved, self.settled, self.available)

    def audit_log(self) -> list[dict[str, Any]]:
        return [dict(e, balance=dict(e["balance"])) for e in self._log]

    def reserve(self, step_id: str, amount: Any) -> Snapshot:
        step_id = self._check_step(step_id)
        hold = to_cents(amount)
        if (
            step_id in self._holds
            or step_id in self._settled_steps
            or step_id in self._released_steps
        ):
            raise DuplicateReservationError(f"step {step_id!r} already reserved")
        if hold > self.available:
            raise OverBudgetError(f"reservation for {step_id!r} exceeds available budget")
        self._holds[step_id] = hold
        self._record("reserve", step_id, amount=hold)
        return self.snapshot()

    def settle(self, step_id: str, actual: Any) -> Snapshot:
        step_id = self._check_step(step_id)
        charge = to_cents(actual)
        if step_id not in self._holds:
            raise InvalidTransitionError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        refund = ZERO
        if charge > hold:
            # An overrun may only draw on budget that is still uncommitted.
            if charge - hold > self.available:
                raise OverBudgetError(f"settlement for {step_id!r} exceeds available budget")
        else:
            refund = hold - charge
        del self._holds[step_id]
        self._settled_steps[step_id] = charge
        self._released_total += refund
        self._record("settle", step_id, reserved=hold, actual=charge, released=refund)
        return self.snapshot()

    def release(self, step_id: str) -> Snapshot:
        step_id = self._check_step(step_id)
        if step_id not in self._holds:
            raise InvalidTransitionError(f"step {step_id!r} has no open reservation")
        hold = self._holds.pop(step_id)
        self._released_steps.add(step_id)
        self._released_total += hold
        self._record("release", step_id, released=hold)
        return self.snapshot()

    def reconcile(self) -> dict[str, Any]:
        """Return a deterministic summary; ``balanced`` verifies the invariant."""
        snap = self.snapshot()
        return {
            **snap.as_dict(),
            "released": str(self._released_total),
            "open_steps": sorted(self._holds),
            "settled_steps": sorted(self._settled_steps),
            "balanced": snap.reserved + snap.settled + snap.available == snap.cap
            and snap.available >= 0,
        }
