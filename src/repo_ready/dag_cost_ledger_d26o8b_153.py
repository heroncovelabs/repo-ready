"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step
runs it places a reservation hold; when it finishes the hold is settled
against the actual charge and any unused remainder is released back to the
available budget::

    available = cap - reserved - settled

Every amount is a :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Each successful
operation appends an :class:`AuditEntry` with a monotonically increasing
sequence number.  Invalid operations raise :class:`LedgerError` and leave
the ledger unchanged.  Only the Python standard library is used.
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


class LedgerError(ValueError):
    """Raised when a ledger operation is invalid."""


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
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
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
    try:
        return number.quantize(_CENTS, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise LedgerError(f"{name} is too large to represent in cents: {value!r}") from None


class WorkflowCostLedger:
    """Tracks reservation holds and settled charges against a budget cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: set[str] = set()
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def reserve(self, step_id: str, amount: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``; refuse if it would exceed the cap."""
        hold = _to_cents("amount", amount)
        if step_id in self._holds or step_id in self._settled_steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {self.available}"
            )
        self._holds[step_id] = hold
        self._reserved += hold
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual: Decimal | int | str) -> AuditEntry:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = _to_cents("actual", actual)
        if step_id in self._settled_steps:
            raise LedgerError(f"step {step_id!r} is already settled")
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no reservation to settle")
        hold = self._holds[step_id]
        if charge > hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}"
            )
        remainder = hold - charge
        del self._holds[step_id]
        self._settled_steps.add(step_id)
        self._reserved -= hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self.available,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._audit.append(entry)
        return entry
