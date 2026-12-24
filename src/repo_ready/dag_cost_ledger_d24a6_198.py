"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap (``workflow_cap_usd``).  Before a step runs it
*reserves* a hold against the cap; when it finishes the hold is *settled* with
the actual charge and any unused remainder is *released* back to the
available balance.  A hold may also be released in full without a charge::

    available = cap - reserved - settled

Each step moves through ``reserved -> settled`` or ``reserved -> released``
exactly once.  The ledger refuses to commit past the cap, negative amounts,
duplicate reservations, settling or releasing a step that holds no
reservation, and settling for more than the hold.

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` with a monotonically increasing
sequence number.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "LedgerError",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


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
    available: Decimal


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


class CostLedger:
    """Track reservations and settlements against a fixed workflow budget."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._closed: set[str] = set()
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold for ``step_id``; return the cent-rounded hold."""
        hold = _to_cents("amount", amount)
        if step_id in self._holds or step_id in self._closed:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self._available():
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available {self._available()}"
            )
        self._holds[step_id] = hold
        self._record("reserve", step_id, hold, _ZERO)
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the step's hold; return the released remainder."""
        charge = _to_cents("actual", actual)
        hold = self._open_hold(step_id, "settle")
        if charge > hold:
            raise LedgerError(f"settling {charge} for step {step_id!r} exceeds its hold {hold}")
        remainder = hold - charge
        self._close(step_id)
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the step's hold without a charge; return the released amount."""
        hold = self._open_hold(step_id, "release")
        self._close(step_id)
        self._released += hold
        self._record("release", step_id, _ZERO, hold)
        return hold

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved(),
            settled=self._settled,
            released=self._released,
            available=self._available(),
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        if step_id not in self._holds:
            state = "already closed" if step_id in self._closed else "not reserved"
            raise LedgerError(f"cannot {action} step {step_id!r}: {state}")
        return self._holds[step_id]

    def _close(self, step_id: str) -> None:
        del self._holds[step_id]
        self._closed.add(step_id)

    def _reserved(self) -> Decimal:
        return sum(self._holds.values(), _ZERO)

    def _available(self) -> Decimal:
        return self._cap - self._reserved() - self._settled

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                available=self._available(),
            )
        )
