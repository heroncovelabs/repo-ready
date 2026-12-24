"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation.

Each step reserves a hold against ``workflow_cap_usd``; settling charges the
actual cost and releases the unused remainder of the hold.  All amounts are
:class:`decimal.Decimal` (floats are rejected) and are rounded half-up to cents.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = ["CostLedger", "LedgerError", "BalanceSnapshot"]

_CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts, over-commitment, or invalid transitions."""


def _money(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} must be Decimal, int or str")
    try:
        d = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{name} is not a valid amount: {value!r}") from exc
    if not d.is_finite():
        raise LedgerError(f"{name} must be finite")
    if d < 0:
        raise LedgerError(f"{name} must not be negative")
    return d.quantize(_CENT, rounding=ROUND_HALF_UP)


def _step(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id:
        raise LedgerError("step_id must be a non-empty string")
    return step_id


@dataclass(frozen=True)
class BalanceSnapshot:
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
    """Ledger of per-step holds and settlements under a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}  # open holds
        self._settled_steps: dict[str, Decimal] = {}
        self._released_steps: set[str] = set()
        self._released_total = Decimal("0.00")
        self._log: list[dict[str, str]] = []

    # -- helpers ---------------------------------------------------------
    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    @property
    def settled(self) -> Decimal:
        return sum(self._settled_steps.values(), Decimal("0.00"))

    @property
    def released(self) -> Decimal:
        return self._released_total

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self.settled

    def _known(self, step: str) -> bool:
        return step in self._holds or step in self._settled_steps or step in self._released_steps

    def _record(self, action: str, step: str, amount: Decimal, **extra: Decimal) -> None:
        entry = {
            "seq": str(len(self._log) + 1),
            "action": action,
            "step_id": step,
            "amount": str(amount),
        }
        entry.update({k: str(v) for k, v in extra.items()})
        self._log.append(entry)

    # -- operations ------------------------------------------------------
    def reserve(self, step_id: str, amount_usd: object) -> Decimal:
        step = _step(step_id)
        amount = _money(amount_usd, "amount_usd")
        if self._known(step):
            raise LedgerError(f"step already reserved: {step}")
        if amount > self.available:
            raise LedgerError(
                f"reservation of {amount} for {step} exceeds available {self.available}"
            )
        self._holds[step] = amount
        self._record("reserve", step, amount)
        return amount

    def settle(self, step_id: str, actual_usd: object) -> Decimal:
        """Charge the actual cost; release any unused hold. Returns released amount."""
        step = _step(step_id)
        actual = _money(actual_usd, "actual_usd")
        if step in self._settled_steps or step in self._released_steps:
            raise LedgerError(f"step already closed: {step}")
        if step not in self._holds:
            raise LedgerError(f"step not reserved: {step}")
        hold = self._holds[step]
        if actual > hold and actual - hold > self.available:
            raise LedgerError(
                f"actual {actual} for {step} exceeds hold {hold} and available {self.available}"
            )
        del self._holds[step]
        self._settled_steps[step] = actual
        remainder = max(hold - actual, Decimal("0.00"))
        self._released_total += remainder
        self._record("settle", step, actual, hold=hold, released=remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel an open hold without charge. Returns the released amount."""
        step = _step(step_id)
        if step not in self._holds:
            if self._known(step):
                raise LedgerError(f"step already closed: {step}")
            raise LedgerError(f"step not reserved: {step}")
        hold = self._holds.pop(step)
        self._released_steps.add(step)
        self._released_total += hold
        self._record("release", step, hold)
        return hold

    # -- reporting -------------------------------------------------------
    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(self._cap, self.reserved, self.settled, self.available)

    def audit_log(self) -> list[dict[str, str]]:
        return [dict(e) for e in self._log]
