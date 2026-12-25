"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a budget cap (``workflow_cap_usd``).  Before a step runs it
places a reservation hold; when it finishes the hold is settled with the
actual charge and any unused remainder is released back to the budget.  A
hold may also be released outright when a step is cancelled::

    available = cap - reserved - settled

Every amount is a :class:`decimal.Decimal` rounded half-up to cents; floats
are rejected so balances are exact and deterministic.  The ledger refuses
negative amounts, holds that would over-commit the cap, duplicate step
reservations, settling or releasing a step without an open hold, and charges
larger than the hold.  Each successful operation appends an ordered audit
entry carrying the balance snapshot taken right after it.  Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "LedgerError",
    "to_cents",
]

_CENTS = Decimal("0.01")

Amount = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Raised when an operation would violate a ledger invariant."""


def to_cents(value: Amount, *, field: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{field} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{field} is not a valid decimal: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"{field} must be finite, got {value!r}")
    if amount < 0:
        raise LedgerError(f"{field} must not be negative, got {value!r}")
    return amount.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a ledger, all in cents."""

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
    """One successful ledger operation, in the order it was applied."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


class CostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: Amount) -> None:
        self._cap = to_cents(workflow_cap_usd, field="workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._closed: set[str] = set()
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), Decimal("0.00"))
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: Amount) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id``."""
        hold = to_cents(amount)
        if step_id in self._holds or step_id in self._closed:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: Amount) -> BalanceSnapshot:
        """Charge ``actual`` against the hold of ``step_id`` and release the rest."""
        charge = to_cents(actual, field="actual")
        hold = self._open_hold(step_id, "settle")
        if charge > hold:
            raise LedgerError(f"charge {charge} for step {step_id!r} exceeds its hold {hold}")
        del self._holds[step_id]
        self._closed.add(step_id)
        self._settled += charge
        self._released += hold - charge
        return self._record("settle", step_id, charge)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the hold of ``step_id`` and return it to the budget."""
        hold = self._open_hold(step_id, "release")
        del self._holds[step_id]
        self._closed.add(step_id)
        self._released += hold
        return self._record("release", step_id, hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        if step_id not in self._holds:
            state = "already closed" if step_id in self._closed else "not reserved"
            raise LedgerError(f"cannot {action} step {step_id!r}: {state}")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                snapshot=snapshot,
            )
        )
        return snapshot
