"""Exact-Decimal cost ledger for multi-step workflows.

Each workflow has a budget cap. Steps place reservation holds against the cap
before running, then settle with their actual charge; any unused part of the
hold is released back to the available balance. All amounts are ``Decimal``
values quantized to whole cents, and every mutation is recorded in an ordered
audit log.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Tuple, Union

CENT = Decimal("0.01")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"

AmountLike = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Raised when a ledger operation is invalid or would exceed the cap."""


def to_cents(value: AmountLike) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents.

    Floats are rejected because they cannot represent most cent values exactly.
    """
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"invalid amount: {value!r}") from exc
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
    released: Decimal
    available: Decimal

    def to_dict(self) -> Dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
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

    def to_dict(self) -> Dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


@dataclass
class _Step:
    hold: Decimal
    state: str = RESERVED


class WorkflowCostLedger:
    """Tracks reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: AmountLike) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: Dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._log: List[AuditEntry] = []

    def reserve(self, step_id: str, amount_usd: AmountLike) -> BalanceSnapshot:
        """Place a hold for ``step_id``; each step may be reserved only once."""
        amount = to_cents(amount_usd)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if amount > self.available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available {self.available}"
            )
        self._steps[step_id] = _Step(hold=amount)
        self._reserved += amount
        return self._record("reserve", step_id, amount, Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: AmountLike) -> BalanceSnapshot:
        """Charge the actual cost of a reserved step and release the remainder."""
        actual = to_cents(actual_usd)
        step = self._require_reserved(step_id, "settle")
        if actual > step.hold:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - actual
        step.state = SETTLED
        self._reserved -= step.hold
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a reserved step without charging it, releasing the full hold."""
        step = self._require_reserved(step_id, "release")
        step.state = RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, Decimal("0.00"), step.hold)

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self.available,
        )

    def step_state(self, step_id: str) -> str:
        if step_id not in self._steps:
            raise LedgerError(f"unknown step {step_id!r}")
        return self._steps[step_id].state

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
