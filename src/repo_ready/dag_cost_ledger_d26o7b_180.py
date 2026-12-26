"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Lifecycle
---------
A :class:`WorkflowCostLedger` is created with a ``workflow_cap_usd`` budget.
Each workflow step moves through a single lifecycle::

    reserve(step, hold)   -> step is RESERVED, ``hold`` counts as reserved
    settle(step, actual)  -> step is SETTLED, ``actual`` counts as settled and
                             ``hold - actual`` is released back to the budget
    release(step)         -> step is RELEASED, the whole hold is returned

Commitments (reserved + settled) may never exceed the cap::

    available = cap - reserved - settled

Every amount is normalised to whole cents with ``ROUND_HALF_UP``.  Floats,
booleans, non-finite and negative values are rejected so the arithmetic stays
exact and deterministic.  Each successful operation appends an
:class:`AuditEntry` carrying a sequence number and the balance snapshot that
resulted from it.  Only the Python standard library is used.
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

_CENT = Decimal("0.01")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an amount is invalid or a step transition is not allowed."""


def to_cents(value: object) -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"amount is not a decimal number: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"amount must not be negative: {value!r}")
    return amount.quantize(_CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger totals at a point in time; ``released`` is cumulative."""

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
    """One successful ledger operation and the balance it produced."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


class WorkflowCostLedger:
    """Track holds, settled charges and released remainders against a cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold for ``step_id``; return the rounded hold amount."""
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents(amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = _RESERVED
        self._record("reserve", step_id, hold, Decimal("0.00"))
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the hold; return the released remainder."""
        hold = self._require_reserved(step_id, "settle")
        charge = to_cents(actual)
        if charge > hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}"
            )
        remainder = hold - charge
        del self._holds[step_id]
        self._charges[step_id] = charge
        self._states[step_id] = _SETTLED
        self._released += remainder
        self._record("settle", step_id, charge, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the hold for ``step_id``; return the released amount."""
        hold = self._require_reserved(step_id, "release")
        del self._holds[step_id]
        self._states[step_id] = _RELEASED
        self._released += hold
        self._record("release", step_id, Decimal("0.00"), hold)
        return hold

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), Decimal("0.00"))
        settled = sum(self._charges.values(), Decimal("0.00"))
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            released=self._released,
            available=self._cap - reserved - settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str | None:
        return self._states.get(step_id)

    def _require_reserved(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: it has no reservation")
        if state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already {state}")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=self.snapshot(),
            )
        )
