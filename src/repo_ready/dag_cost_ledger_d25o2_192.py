"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(Exception):
    """Base error for ledger violations."""


class InvalidAmountError(LedgerError):
    """Amount is negative, non-finite or of an unsupported type."""


class OverBudgetError(LedgerError):
    """Operation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """Step is not in a state that allows the operation."""


def to_cents(value: Any) -> Decimal:
    """Convert to an exact, non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)):
        raise InvalidAmountError("amount must be Decimal, int or str, not float/bool")
    try:
        d = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception as exc:
        raise InvalidAmountError(f"invalid amount: {value!r}") from exc
    if not d.is_finite():
        raise InvalidAmountError("amount must be finite")
    if d < 0:
        raise InvalidAmountError("amount must not be negative")
    return d.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    detail: str = ""


class CostLedger:
    def __init__(self, workflow_cap_usd: Any) -> None:
        self.workflow_cap_usd = to_cents(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._released: dict[str, Decimal] = {}
        self._cancelled: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), ZERO)

    @property
    def settled(self) -> Decimal:
        return sum(self._settled.values(), ZERO)

    @property
    def released(self) -> Decimal:
        return sum(self._released.values(), ZERO)

    @property
    def available(self) -> Decimal:
        return self.workflow_cap_usd - self.reserved - self.settled

    def _record(self, action: str, step_id: str, amount: Decimal, detail: str = "") -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount, detail))

    @staticmethod
    def _check_step(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")

    def reserve(self, step_id: str, amount: Any) -> Decimal:
        self._check_step(step_id)
        amt = to_cents(amount)
        if step_id in self._holds or step_id in self._settled or step_id in self._cancelled:
            raise InvalidTransitionError(f"step {step_id!r} already reserved")
        if amt > self.available:
            raise OverBudgetError(
                f"reservation {amt} for {step_id!r} exceeds available {self.available}"
            )
        self._holds[step_id] = amt
        self._record("reserve", step_id, amt)
        return amt

    def settle(self, step_id: str, actual: Any) -> Decimal:
        """Settle a step at its actual cost; returns the released remainder."""
        self._check_step(step_id)
        act = to_cents(actual)
        if step_id not in self._holds:
            raise InvalidTransitionError(f"step {step_id!r} has no active reservation")
        hold = self._holds[step_id]
        if act > hold and act - hold > self.available:
            raise OverBudgetError(
                f"settlement {act} for {step_id!r} exceeds hold {hold} and available budget"
            )
        del self._holds[step_id]
        self._settled[step_id] = act
        refund = max(hold - act, ZERO)
        self._released[step_id] = refund
        self._record("settle", step_id, act, f"hold={hold} released={refund}")
        return refund

    def release(self, step_id: str) -> Decimal:
        """Cancel an active reservation, returning the full hold."""
        self._check_step(step_id)
        if step_id not in self._holds:
            raise InvalidTransitionError(f"step {step_id!r} has no active reservation")
        hold = self._holds.pop(step_id)
        self._cancelled.add(step_id)
        self._released[step_id] = hold
        self._record("release", step_id, hold)
        return hold

    def snapshot(self) -> dict[str, str]:
        return {
            "cap": str(self.workflow_cap_usd),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }

    def audit_log(self) -> list[dict[str, Any]]:
        return [
            {
                "seq": e.seq,
                "action": e.action,
                "step_id": e.step_id,
                "amount": str(e.amount),
                "detail": e.detail,
            }
            for e in self._log
        ]
