"""Exact-Decimal multi-step workflow cost ledger with reservation holds.

A workflow has a USD cap. Each step first *reserves* a hold, then *settles*
with the actual charge; the unused remainder is released back to the pool.
All arithmetic uses :class:`decimal.Decimal`, quantized to whole cents.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

CENT = Decimal("0.01")


class LedgerError(Exception):
    """Base class for ledger errors."""


class InvalidAmountError(LedgerError):
    """Amount is not a finite, non-negative Decimal-compatible value."""


class OverBudgetError(LedgerError):
    """Operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """Step already has a reservation."""


class InvalidTransitionError(LedgerError):
    """Step is not in a state that allows the requested operation."""


def to_cents(value: Any) -> Decimal:
    """Convert to a non-negative Decimal rounded half-up to cents.

    Floats are rejected so no binary rounding error can enter the ledger.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise InvalidAmountError(f"unsupported amount type: {type(value).__name__}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise InvalidAmountError(f"invalid amount: {value!r}") from exc
    if not amount.is_finite():
        raise InvalidAmountError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise InvalidAmountError(f"amount must be non-negative: {value!r}")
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
    """Tracks cap, open holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: dict[str, Decimal] = {}
        self._released = Decimal("0.00")
        self._log: list[dict[str, Any]] = []

    # -- state ---------------------------------------------------------
    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    @property
    def settled(self) -> Decimal:
        return sum(self._settled_steps.values(), Decimal("0.00"))

    @property
    def released(self) -> Decimal:
        return self._released

    def snapshot(self) -> Snapshot:
        reserved, settled = self.reserved, self.settled
        return Snapshot(self._cap, reserved, settled, self._cap - reserved - settled)

    @property
    def audit_log(self) -> list[dict[str, Any]]:
        return [dict(e) for e in self._log]

    def _record(self, action: str, step_id: str, **amounts: Decimal) -> None:
        entry: dict[str, Any] = {"seq": len(self._log) + 1, "action": action, "step_id": step_id}
        entry.update({k: str(v) for k, v in amounts.items()})
        entry["balance"] = self.snapshot().as_dict()
        self._log.append(entry)

    # -- operations ----------------------------------------------------
    def reserve(self, step_id: str, amount_usd: Any) -> Decimal:
        amount = to_cents(amount_usd)
        if step_id in self._holds or step_id in self._settled_steps:
            raise DuplicateReservationError(f"step already reserved: {step_id}")
        if amount > self.snapshot().available:
            raise OverBudgetError(
                f"reservation {amount} for {step_id} exceeds available {self.snapshot().available}"
            )
        self._holds[step_id] = amount
        self._record("reserve", step_id, amount=amount)
        return amount

    def settle(self, step_id: str, actual_usd: Any) -> Decimal:
        """Settle a held step; returns the released remainder (refund)."""
        actual = to_cents(actual_usd)
        if step_id not in self._holds:
            state = "already settled" if step_id in self._settled_steps else "unreserved"
            raise InvalidTransitionError(f"cannot settle {state} step: {step_id}")
        hold = self._holds[step_id]
        if actual > hold:
            extra = actual - hold
            if extra > self.snapshot().available:
                raise OverBudgetError(
                    f"charge {actual} for {step_id} exceeds hold {hold} and available budget"
                )
        del self._holds[step_id]
        self._settled_steps[step_id] = actual
        refund = max(hold - actual, Decimal("0.00"))
        self._released += refund
        self._record("settle", step_id, hold=hold, actual=actual, released=refund)
        return refund

    def release(self, step_id: str) -> Decimal:
        """Cancel an open hold without charge."""
        if step_id not in self._holds:
            raise InvalidTransitionError(f"no open hold to release: {step_id}")
        hold = self._holds.pop(step_id)
        self._released += hold
        self._record("release", step_id, released=hold)
        return hold

    def reconcile(self) -> dict[str, str]:
        """Return a deterministic summary; raises if the books do not balance."""
        snap = self.snapshot()
        if snap.reserved + snap.settled + snap.available != snap.cap or snap.available < 0:
            raise LedgerError("ledger out of balance")
        out = snap.as_dict()
        out["released"] = str(self._released)
        out["open_steps"] = ",".join(sorted(self._holds))
        return out
