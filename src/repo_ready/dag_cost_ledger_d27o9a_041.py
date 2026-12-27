"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget, ``workflow_cap_usd``.  Before a step runs it
places a reservation hold against the budget; when the step finishes the hold
is settled with the actual charge and any unused remainder is released back to
the available balance.  A hold may also be released in full without a charge
(for example when a step is skipped).

Each step moves through these states::

    reserved --settle--> settled
    reserved --release-> released

Any other transition raises :class:`LedgerError`.  The ledger never commits
more than the cap: ``reserved + settled <= cap`` holds at all times, and
``available = cap - reserved - settled``.

All arithmetic uses :class:`decimal.Decimal`; floats are rejected.  Amounts
are rounded half-up to whole cents on entry so every balance is exact.  Every
successful operation appends an :class:`AuditEntry` carrying a sequence number
and the resulting :class:`BalanceSnapshot`, so replaying the same operations
always yields the same log.  Only the Python standard library is used.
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

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget holds and invalid transitions."""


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
    """Point-in-time balances of a workflow ledger, all in USD cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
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
    """One ledger operation and the balances immediately after it."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


@dataclass
class _Hold:
    amount: Decimal
    state: str = _RESERVED


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, _Hold] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the budget."""
        if not step_id:
            raise LedgerError("step_id must be a non-empty string")
        if step_id in self._holds:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = _to_cents("amount", amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = _Hold(hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual`` against the hold for ``step_id`` and release the rest."""
        hold = self._open_hold(step_id, "settle")
        charge = _to_cents("actual", actual)
        if charge > hold.amount:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its reservation {hold.amount}"
            )
        remainder = hold.amount - charge
        hold.state = _SETTLED
        self._reserved -= hold.amount
        self._settled += charge
        self._released += remainder
        snapshot = self._record("settle", step_id, charge)
        if remainder:
            self._record("release", step_id, remainder)
        return snapshot

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the hold for ``step_id`` without charging anything."""
        hold = self._open_hold(step_id, "release")
        hold.state = _RELEASED
        self._reserved -= hold.amount
        self._released += hold.amount
        return self._record("release", step_id, hold.amount)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """All recorded operations in the order they happened."""
        return tuple(self._audit)

    def _open_hold(self, step_id: str, action: str) -> _Hold:
        hold = self._holds.get(step_id)
        if hold is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if hold.state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {hold.state}")
        return hold

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(AuditEntry(len(self._audit) + 1, action, step_id, amount, snapshot))
        return snapshot
