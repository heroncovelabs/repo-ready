"""Exact-Decimal cost ledger for multi-step workflows.

Each workflow has a fixed ``workflow_cap_usd`` budget.  Steps place a
reservation hold before running, then either settle with their actual charge
(any unused part of the hold is released back to the budget) or release the
hold entirely.  All amounts are :class:`decimal.Decimal` values rounded to
whole cents with ``ROUND_HALF_UP``; floats are rejected to keep arithmetic
exact.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Tuple, Union

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"

Amount = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Raised when a ledger operation is invalid."""


def to_cents(value: Amount) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded to whole cents."""
    if isinstance(value, (float, bool)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"invalid amount: {value!r}") from None
    if not amount.is_finite():
        raise LedgerError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"amount must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> Dict[str, str]:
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
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    status: str = RESERVED
    charged: Decimal = ZERO


class CostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Amount) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: Dict[str, _Step] = {}
        self._reserved = ZERO
        self._settled = ZERO
        self._released = ZERO
        self._audit: List[AuditEntry] = []

    @property
    def released_total(self) -> Decimal:
        """Total of hold amounts returned to the budget."""
        return self._released

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_status(self, step_id: str) -> str:
        return self._require_step(step_id).status

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: Amount) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse duplicates and over-commitment."""
        hold = to_cents(amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold, ZERO)

    def settle(self, step_id: str, actual: Amount) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = to_cents(actual)
        step = self._require_active(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.status = SETTLED
        step.charged = charge
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without charging anything."""
        step = self._require_active(step_id, "release")
        step.status = RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, ZERO, step.hold)

    def _require_step(self, step_id: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"step {step_id!r} has no reservation")
        return step

    def _require_active(self, step_id: str, action: str) -> _Step:
        step = self._require_step(step_id)
        if step.status != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.status}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
