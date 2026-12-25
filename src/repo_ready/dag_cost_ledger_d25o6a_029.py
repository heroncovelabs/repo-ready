"""Exact-Decimal cost ledger for a multi-step workflow.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold on part of the budget; when the step finishes the
hold is settled with the actual charge and any unused remainder is released
back to the workflow.  A hold can also be released in full when a step is
cancelled.

Each step moves through ``reserved -> settled`` or ``reserved -> released``
exactly once.  The ledger rejects negative amounts, floats, duplicate
reservations for the same step, settling or releasing a step that holds no
reservation, settling above the held amount, and any reservation that would
commit more than the cap.

Balances are tracked with :class:`decimal.Decimal` only; every amount is
rounded half-up to whole cents on entry::

    committed = reserved + settled
    available = cap - committed

Every successful operation appends an :class:`AuditEntry` carrying a
:class:`BalanceSnapshot` taken immediately after it, so the audit log is a
deterministic, ordered replay of the ledger.  Only the Python standard
library is used.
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
    """Raised when an operation would break a ledger invariant."""


@dataclass(frozen=True)
class BalanceSnapshot:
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
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot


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


class WorkflowCostLedger:
    """Budget cap, reservation holds and settled charges for one workflow."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._released: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), _ZERO)
        settled = sum(self._settled.values(), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for ``step_id``."""
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._holds or step_id in self._settled or step_id in self._released:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = amount
        return self._record("reserve", step_id, amount)

    def settle(self, step_id: str, actual_usd: object) -> Decimal:
        """Charge ``actual_usd`` against the step's hold and release the remainder.

        Returns the released remainder.
        """
        actual = _to_cents("actual_usd", actual_usd)
        hold = self._open_hold(step_id)
        if actual > hold:
            raise LedgerError(f"actual {actual} for step {step_id!r} exceeds its hold {hold}")
        del self._holds[step_id]
        self._settled[step_id] = actual
        self._record("settle", step_id, actual)
        remainder = hold - actual
        if remainder:
            self._record("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the step's hold, returning the full amount to the budget."""
        hold = self._open_hold(step_id)
        del self._holds[step_id]
        self._released.add(step_id)
        self._record("release", step_id, hold)
        return hold

    def _open_hold(self, step_id: str) -> Decimal:
        if step_id not in self._holds:
            if step_id in self._settled or step_id in self._released:
                raise LedgerError(f"step {step_id!r} is already closed")
            raise LedgerError(f"step {step_id!r} has no reservation")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount, balance))
        return balance
