"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap (``workflow_cap_usd``). Each step first
reserves a hold against the cap, then either settles with its actual charge
(releasing any unused remainder of the hold) or releases the hold entirely.
All amounts are :class:`~decimal.Decimal` values quantized to whole cents;
floats are refused so no binary rounding error can leak into the books.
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

AmountLike = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Raised when a ledger operation is invalid or would break the budget."""


def to_cents(value: AmountLike) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"amount is not a valid decimal: {value!r}") from exc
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

    def as_dict(self) -> Dict[str, str]:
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
    balance: BalanceSnapshot

    def as_dict(self) -> Dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "balance": self.balance.as_dict(),
        }


@dataclass
class _Step:
    hold: Decimal
    state: str = RESERVED
    settled: Decimal = ZERO
    released: Decimal = ZERO


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: AmountLike) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: Dict[str, _Step] = {}
        self._log: List[AuditEntry] = []

    @property
    def reserved(self) -> Decimal:
        return sum((s.hold for s in self._steps.values() if s.state == RESERVED), ZERO)

    @property
    def settled(self) -> Decimal:
        return sum((s.settled for s in self._steps.values()), ZERO)

    @property
    def released(self) -> Decimal:
        return sum((s.released for s in self._steps.values()), ZERO)

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self.settled

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> str:
        return self._require_step(step_id).state

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self.reserved,
            settled=self.settled,
            available=self.available,
        )

    def reserve(self, step_id: str, amount: AmountLike) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse duplicates and over-commitment."""
        hold = to_cents(amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available {self.available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: AmountLike) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = to_cents(actual)
        step = self._require_reserved(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        step.state = SETTLED
        step.settled = charge
        step.released = step.hold - charge
        snapshot = self._record("settle", step_id, charge)
        if step.released > 0:
            snapshot = self._record("release", step_id, step.released)
        return snapshot

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without charging anything."""
        step = self._require_reserved(step_id, "release")
        step.state = RELEASED
        step.released = step.hold
        return self._record("release", step_id, step.hold)

    def _require_step(self, step_id: str) -> _Step:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._require_step(step_id)
        if step.state != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {step.state!r}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount, snapshot))
        return snapshot
