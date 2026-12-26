"""Exact-Decimal cost ledger for multi-step workflows.

Each step reserves a hold against the workflow budget cap before it runs.
When the step finishes, the hold is settled with the actual charge and any
unused remainder is released back to the available balance.  All amounts are
``Decimal`` values quantized to whole cents; floats are refused so that no
binary rounding error can leak into the ledger.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Tuple, Union

CENT = Decimal("0.01")

Amount = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget requests or bad transitions."""


def to_cents(value: Amount) -> Decimal:
    """Convert *value* to a Decimal rounded half-up to whole cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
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
    state: str
    charge: Decimal = Decimal("0.00")


RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class WorkflowCostLedger:
    """Tracks reservations, settlements and releases against a budget cap."""

    def __init__(self, workflow_cap_usd: Amount) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: Dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: List[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Total of hold remainders returned to the available balance."""
        return self._released

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str:
        return self._get_step(step_id).state

    def reserve(self, step_id: str, amount: Amount) -> BalanceSnapshot:
        """Place a hold for *step_id*; refuses duplicates and over-commitment."""
        hold = to_cents(amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=hold, state=RESERVED)
        self._reserved += hold
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual: Amount) -> BalanceSnapshot:
        """Charge *actual* against the step's hold and release the remainder."""
        charge = to_cents(actual)
        step = self._get_reserved_step(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"charge {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = SETTLED
        step.charge = charge
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without charging anything."""
        step = self._get_reserved_step(step_id, "release")
        step.state = RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, Decimal("0.00"), step.hold)

    def _get_step(self, step_id: str) -> _Step:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def _get_reserved_step(self, step_id: str, action: str) -> _Step:
        step = self._get_step(step_id)
        if step.state != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {step.state!r}")
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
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
