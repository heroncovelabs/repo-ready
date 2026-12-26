"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold; when it finishes the hold is settled against
the actual charge and any unused remainder is released back to the budget.
A hold may also be released in full without any charge.

Each step moves through ``reserved -> settled`` or ``reserved -> released``
exactly once.  Invariants enforced by :class:`WorkflowCostLedger`:

* ``reserved + settled <= cap`` at all times (no over-commitment);
* amounts are non-negative and rounded half-up to whole cents;
* a step id can be reserved only once, and only a step with an open hold
  can be settled or released;
* an actual charge may not exceed the step's hold.

All arithmetic uses :class:`decimal.Decimal`; floats are rejected so results
are exact and deterministic.  Every successful operation appends an
:class:`AuditEntry` carrying the balance snapshot taken right after it.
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
    """Raised when an operation would violate a ledger invariant."""


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise LedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances; ``available = cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ledger operation, numbered from 1 in the order it happened."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._closed: set[str] = set()
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of hold remainders returned to the budget."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), _ZERO)
        settled = sum(self._charges.values(), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse if it exceeds the available budget."""
        if step_id in self._holds or step_id in self._closed:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = _to_cents("amount", amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the hold and release the remainder, which is returned."""
        hold = self._open_hold(step_id, "settle")
        charge = _to_cents("actual", actual)
        if charge > hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}"
            )
        remainder = hold - charge
        self._close(step_id)
        self._charges[step_id] = charge
        self._released += remainder
        self._record("settle", step_id, charge)
        if remainder:
            self._record("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the hold for ``step_id`` without a charge; return the released amount."""
        hold = self._open_hold(step_id, "release")
        self._close(step_id)
        self._released += hold
        self._record("release", step_id, hold)
        return hold

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        if step_id in self._closed:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already closed")
        if step_id not in self._holds:
            raise LedgerError(f"cannot {action} step {step_id!r}: it has no reservation")
        return self._holds[step_id]

    def _close(self, step_id: str) -> None:
        del self._holds[step_id]
        self._closed.add(step_id)

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(len(self._audit) + 1, action, step_id, amount, snapshot)
        )
        return snapshot
