"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation.

Each step reserves a hold against ``workflow_cap_usd`` and is later settled
with its actual charge; the unused remainder is released.  Amounts are
rounded half-up to cents.  Floats and bools are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = ["LedgerError", "CostLedger", "Snapshot", "AuditEntry"]

_CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised for invalid amounts, transitions or over-commitment."""


def _money(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} has unsupported type {type(value).__name__}")
    try:
        d = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    if not d.is_finite():
        raise LedgerError(f"{name} must be finite")
    if d < 0:
        raise LedgerError(f"{name} must not be negative")
    return d.quantize(_CENT, rounding=ROUND_HALF_UP)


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


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal


class CostLedger:
    """Tracks cap, open holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}  # open holds
        self._settled_steps: dict[str, Decimal] = {}
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @staticmethod
    def _step(step_id: object) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _record(self, action: str, step: str, amount: Decimal, released: Decimal = _ZERO) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step, amount, released))

    @property
    def released_total(self) -> Decimal:
        return self._released

    def snapshot(self) -> Snapshot:
        reserved = sum(self._holds.values(), _ZERO)
        settled = sum(self._settled_steps.values(), _ZERO)
        return Snapshot(self._cap, reserved, settled, self._cap - reserved - settled)

    def reserve(self, step_id: str, amount_usd: object) -> Snapshot:
        step = self._step(step_id)
        amount = _money(amount_usd, "amount_usd")
        if step in self._holds or step in self._settled_steps:
            raise LedgerError(f"step {step!r} already reserved")
        if amount > self.snapshot().available:
            raise LedgerError(f"reservation for {step!r} exceeds available budget")
        self._holds[step] = amount
        self._record("reserve", step, amount)
        return self.snapshot()

    def settle(self, step_id: str, actual_usd: object) -> Snapshot:
        step = self._step(step_id)
        actual = _money(actual_usd, "actual_usd")
        if step in self._settled_steps:
            raise LedgerError(f"step {step!r} already settled")
        if step not in self._holds:
            raise LedgerError(f"step {step!r} has no reservation")
        hold = self._holds[step]
        if actual > hold:
            raise LedgerError(f"actual charge for {step!r} exceeds its reservation")
        del self._holds[step]
        self._settled_steps[step] = actual
        remainder = hold - actual
        self._released += remainder
        self._record("settle", step, actual, remainder)
        return self.snapshot()

    def release(self, step_id: str) -> Snapshot:
        """Cancel an open hold, releasing it in full."""
        step = self._step(step_id)
        if step not in self._holds:
            raise LedgerError(f"step {step!r} has no open reservation")
        hold = self._holds.pop(step)
        self._released += hold
        self._record("release", step, _ZERO, hold)
        return self.snapshot()

    def audit_log(self) -> list[AuditEntry]:
        return list(self._log)
