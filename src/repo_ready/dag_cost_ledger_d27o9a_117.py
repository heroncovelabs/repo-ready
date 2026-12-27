"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold; when it finishes the hold is settled against the
actual charge and any unspent remainder is released back to the budget.  A
hold may also be released in full without settling (for example when a step
is skipped).

Balances::

    available = cap - reserved - settled

Every amount is a :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Each successful
operation appends an :class:`AuditEntry` carrying the balance snapshot taken
after the operation, so the audit log replays in order.  Only the Python
standard library is used.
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
    """Raised when a ledger operation is invalid or would exceed the cap."""


def to_cents(value: object, *, name: str = "amount") -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"{name} must be finite, got {value!r}")
    if amount < 0:
        raise LedgerError(f"{name} must not be negative, got {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time ledger balances, all in cents."""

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
    """One successful ledger operation and the balances after it."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


@dataclass
class _Hold:
    amount: Decimal
    state: str = RESERVED


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, name="workflow_cap_usd")
        self._holds: dict[str, _Hold] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def step_state(self, step_id: str) -> str | None:
        """Return ``reserved``, ``settled``, ``released`` or ``None`` if unknown."""
        hold = self._holds.get(step_id)
        return hold.state if hold else None

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; each step may be reserved only once."""
        cents = to_cents(amount)
        if step_id in self._holds:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if cents > available:
            raise LedgerError(
                f"reserving {cents} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = _Hold(cents)
        self._reserved += cents
        return self._record("reserve", step_id, cents)

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the step's hold and release the remainder.

        Returns the released remainder.  The actual charge may not exceed the hold.
        """
        cents = to_cents(actual, name="actual")
        hold = self._open_hold(step_id, "settle")
        if cents > hold.amount:
            raise LedgerError(
                f"actual charge {cents} for step {step_id!r} exceeds its hold {hold.amount}"
            )
        remainder = hold.amount - cents
        hold.state = SETTLED
        self._reserved -= hold.amount
        self._settled += cents
        self._released += remainder
        self._record("settle", step_id, cents)
        if remainder:
            self._record("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the step's hold in full without charging; return the amount released."""
        hold = self._open_hold(step_id, "release")
        hold.state = RELEASED
        self._reserved -= hold.amount
        self._released += hold.amount
        self._record("release", step_id, hold.amount)
        return hold.amount

    def _open_hold(self, step_id: str, action: str) -> _Hold:
        hold = self._holds.get(step_id)
        if hold is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if hold.state != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {hold.state}")
        return hold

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
