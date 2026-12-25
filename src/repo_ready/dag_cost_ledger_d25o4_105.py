"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation.

Each step reserves a hold against the workflow cap, then settles with its
actual charge; the unused remainder of the hold is released.  Amounts are
:class:`decimal.Decimal` (or int/str, converted exactly), rounded half-up to
cents.  Floats and bools are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = ["LedgerError", "Snapshot", "CostLedger"]

_CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts or invalid ledger transitions."""


def _money(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    try:
        d = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid amount: {value!r}") from None
    if not d.is_finite():
        raise LedgerError(f"{name} must be finite")
    d = d.quantize(_CENT, rounding=ROUND_HALF_UP)
    if d < 0:
        raise LedgerError(f"{name} must not be negative")
    return d


@dataclass(frozen=True)
class Snapshot:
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


class CostLedger:
    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}  # open holds
        self._closed: dict[str, Decimal] = {}  # step -> settled charge (0 if cancelled)
        self._settled = Decimal("0.00")
        self._log: list[dict[str, object]] = []

    def _check_step(self, step_id: object) -> str:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(
            {
                "seq": len(self._log) + 1,
                "action": action,
                "step_id": step_id,
                "amount": str(amount),
                "released": str(released),
            }
        )

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    def snapshot(self) -> Snapshot:
        reserved = self.reserved
        return Snapshot(self._cap, reserved, self._settled, self._cap - reserved - self._settled)

    def audit_log(self) -> list[dict[str, object]]:
        return [dict(e) for e in self._log]

    def reserve(self, step_id: str, amount_usd: object) -> Snapshot:
        step = self._check_step(step_id)
        amount = _money(amount_usd, "amount_usd")
        if step in self._holds or step in self._closed:
            raise LedgerError(f"step already reserved: {step}")
        if amount > self.snapshot().available:
            raise LedgerError(f"reservation of {amount} for {step} exceeds available budget")
        self._holds[step] = amount
        self._record("reserve", step, amount, Decimal("0.00"))
        return self.snapshot()

    def settle(self, step_id: str, actual_usd: object) -> Snapshot:
        step = self._check_step(step_id)
        actual = _money(actual_usd, "actual_usd")
        if step not in self._holds:
            raise LedgerError(f"step has no open reservation: {step}")
        hold = self._holds[step]
        if actual > hold:
            raise LedgerError(f"actual {actual} for {step} exceeds reservation {hold}")
        del self._holds[step]
        self._closed[step] = actual
        self._settled += actual
        self._record("settle", step, actual, hold - actual)
        return self.snapshot()

    def release(self, step_id: str) -> Snapshot:
        """Cancel an open hold, returning the full amount to available."""
        step = self._check_step(step_id)
        if step not in self._holds:
            raise LedgerError(f"step has no open reservation: {step}")
        hold = self._holds.pop(step)
        self._closed[step] = Decimal("0.00")
        self._record("release", step, Decimal("0.00"), hold)
        return self.snapshot()
