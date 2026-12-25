"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`CostLedger` tracks one workflow's budget cap (``workflow_cap_usd``)
and, per step, the lifecycle of its spend:

* ``reserve`` places a hold for the step's expected cost.  The hold must fit
  inside the remaining available budget, so the workflow can never commit
  past its cap.
* ``settle`` reconciles the hold against the actual charge.  The actual
  amount must not exceed the hold; any unused remainder is released back to
  the available budget.
* ``release`` cancels a hold entirely without charging anything.

Each step may be reserved once and closed (settled or released) once.  All
amounts are :class:`decimal.Decimal` rounded half-up to whole cents; floats
are rejected so arithmetic stays exact.  Balances satisfy::

    available = cap - reserved - settled

Every successful operation appends an :class:`AuditEntry` holding a
monotonically increasing sequence number and the resulting
:class:`BalanceSnapshot`.  Failed operations leave the ledger untouched.
Only the Python standard library is used.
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

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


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
    """Point-in-time balances of a ledger, all in cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return the balances as fixed-order strings for stable serialization."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation and the balances it produced.

    ``amount`` is the hold placed (``reserve``), the actual charge
    (``settle``) or zero (``release``); ``released`` is the part of the hold
    returned to the available budget.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    snapshot: BalanceSnapshot


class CostLedger:
    """Budget ledger for one workflow; see the module docstring for rules."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Audit entries in the order the operations happened."""
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> AuditEntry:
        """Place a hold of ``amount`` for ``step_id`` within the available budget."""
        hold = _to_cents("amount", amount)
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = _RESERVED
        self._reserved += hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: Decimal | int | str) -> AuditEntry:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = _to_cents("actual", actual)
        hold = self._open_hold(step_id, "settle")
        if charge > hold:
            raise LedgerError(f"actual charge {charge} for step {step_id!r} exceeds hold {hold}")
        self._states[step_id] = _SETTLED
        self._reserved -= hold
        self._settled += charge
        return self._record("settle", step_id, charge, hold - charge)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the step's hold without charging it."""
        hold = self._open_hold(step_id, "release")
        self._states[step_id] = _RELEASED
        self._reserved -= hold
        return self._record("release", step_id, _ZERO, hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {state}")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            snapshot=self.snapshot(),
        )
        self._audit.append(entry)
        return entry
