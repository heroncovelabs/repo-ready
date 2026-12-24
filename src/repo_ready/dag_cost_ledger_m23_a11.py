"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold; when it finishes the hold is settled at the
actual charge and any unused remainder is released back to the budget.  A
hold may also be released in full without settling (for example when a step
is skipped).

Each step moves through exactly one of these transitions::

    reserve -> settle
    reserve -> release

Invariants:

* ``reserved + settled <= cap`` at all times, so the workflow can never be
  over-committed.
* ``available = cap - reserved - settled``.

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents.
Floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` holding the balance snapshot taken
right after it.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget requests or invalid transitions."""


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite")
    if number < 0:
        raise LedgerError(f"{name} must not be negative")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances at one point in time."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as strings, in a fixed key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation.

    ``amount`` is the hold for ``reserve``, the actual charge for ``settle``
    and zero for ``release``; ``released`` is the remainder returned to the
    budget by the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._closed: set[str] = set()
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse if it would exceed the cap."""
        hold = _to_cents("amount", amount)
        if step_id in self._holds or step_id in self._closed:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual`` against the hold and release the remainder."""
        charge = _to_cents("actual", actual)
        hold = self._open_hold(step_id, "settle")
        if charge > hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}"
            )
        remainder = hold - charge
        del self._holds[step_id]
        self._closed.add(step_id)
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the hold for ``step_id`` without charging anything."""
        hold = self._open_hold(step_id, "release")
        del self._holds[step_id]
        self._closed.add(step_id)
        self._released += hold
        return self._record("release", step_id, _ZERO, hold)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - reserved - self._settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        if step_id in self._closed:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already closed")
        if step_id not in self._holds:
            raise LedgerError(f"cannot {action} step {step_id!r}: it has no reservation")
        return self._holds[step_id]

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
