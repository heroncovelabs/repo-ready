"""Exact-Decimal cost ledger for a multi-step workflow.

A workflow has a budget cap (``workflow_cap_usd``).  Before a step runs, the
ledger places a *reservation hold* for its estimated cost; the hold counts
against the cap so concurrent steps can never over-commit the budget.  When
the step finishes it is *settled* with its actual charge, and any unused part
of the hold is *released* back to the available balance.  A hold may also be
released in full without a charge (for example when the step is skipped)::

    available = cap - reserved - settled

Every amount is a :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Each successful
operation appends an :class:`AuditEntry` carrying the balance snapshot taken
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

CENT = Decimal("0.01")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget holds and invalid transitions."""


def to_cents(value: object, *, field: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{field} is not a valid decimal: {value!r}") from None
    if not amount.is_finite():
        raise LedgerError(f"{field} must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"{field} must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a workflow ledger."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as strings in a fixed key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ledger operation and the balances right after it."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


class WorkflowCostLedger:
    """Track reservation holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, field="workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of hold remainders returned to the available balance."""
        return self._released

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), Decimal("0.00"))
        settled = sum(self._charges.values(), Decimal("0.00"))
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse holds that exceed the available budget."""
        hold = to_cents(amount)
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation ({self._states[step_id]})")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = _RESERVED
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the hold of ``step_id`` and release the remainder."""
        charge = to_cents(actual, field="actual")
        hold = self._open_hold(step_id, "settle")
        if charge > hold:
            raise LedgerError(f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}")
        del self._holds[step_id]
        self._charges[step_id] = charge
        self._states[step_id] = _SETTLED
        self._record("settle", step_id, charge)
        return self._release_amount(step_id, hold - charge)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Drop the whole hold of ``step_id`` without charging it."""
        hold = self._open_hold(step_id, "release")
        del self._holds[step_id]
        self._states[step_id] = _RELEASED
        return self._release_amount(step_id, hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {state}")
        return self._holds[step_id]

    def _release_amount(self, step_id: str, amount: Decimal) -> BalanceSnapshot:
        if amount == 0:
            return self.snapshot()
        self._released += amount
        return self._record("release", step_id, amount)

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                snapshot=snapshot,
            )
        )
        return snapshot
