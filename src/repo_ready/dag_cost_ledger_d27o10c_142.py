"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then is either *settled* with its actual charge (any unused part of the hold
is released back to the available budget) or *released* entirely::

    available = cap - reserved - settled

Every amount is converted to :class:`decimal.Decimal` and rounded half-up to
whole cents; floats and bools are rejected so results are exact.  Invalid
operations raise :class:`LedgerError` and leave the ledger unchanged.  Each
successful operation appends an :class:`AuditEntry` carrying a sequence
number and the resulting :class:`BalanceSnapshot`.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised when a ledger operation is invalid."""


def to_cents(value: object) -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"amount must be Decimal, int or str, got {type(value).__name__}")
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

    def as_dict(self) -> dict[str, str]:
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
    snapshot: BalanceSnapshot

    def as_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "snapshot": self.snapshot.as_dict(),
        }


class WorkflowCostLedger:
    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str | None:
        return self._states.get(step_id)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), Decimal("0.00"))
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        hold = to_cents(amount)
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = RESERVED
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` for ``step_id`` and release the unused hold."""
        charge = to_cents(actual)
        hold = self._active_hold(step_id, "settle")
        if charge > hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}"
            )
        del self._holds[step_id]
        self._states[step_id] = SETTLED
        self._settled += charge
        self._released += hold - charge
        return self._record("settle", step_id, charge)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the whole hold for ``step_id`` without charging it."""
        hold = self._active_hold(step_id, "release")
        del self._holds[step_id]
        self._states[step_id] = RELEASED
        self._released += hold
        return self._record("release", step_id, hold)

    def _active_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if state != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {state}")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snap = self.snapshot()
        self._audit.append(AuditEntry(len(self._audit) + 1, action, step_id, amount, snap))
        return snap
