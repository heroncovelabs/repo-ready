"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks spend for one workflow against a fixed
``workflow_cap_usd``.  Each step follows a strict lifecycle::

    reserve(step_id, amount)   -> step holds ``amount`` against the cap
    settle(step_id, actual)    -> ``actual`` is charged, ``hold - actual`` released
    release(step_id)           -> the whole hold is released, nothing charged

The committed total (reserved holds plus settled charges) can never exceed
the cap.  A step may be reserved only once, and only a step whose hold is
still open can be settled or released.  Settling may charge less than the
hold (the remainder is refunded to the available balance) but never more.

All amounts are :class:`decimal.Decimal`; floats are rejected.  Inputs are
rounded half-up to whole cents before use, so every balance is exact.
Every successful operation appends an :class:`AuditEntry` carrying a
:class:`BalanceSnapshot` taken immediately after the change.  Only the
Python standard library is used.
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
    """Raised when an operation would violate the ledger's rules."""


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
    """One ledger operation, numbered in the order it was applied."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    status: str
    charged: Decimal = _ZERO


def _to_cents(name: str, value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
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
    """Budget ledger for one workflow; see the module docstring for the rules."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold for ``step_id``; return the cent-rounded hold."""
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold, status=_RESERVED)
        self._reserved += hold
        self._record("reserve", step_id, hold, _ZERO)
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the step's hold; return the released remainder."""
        charge = _to_cents("actual", actual)
        step = self._open_step(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"settling {charge} for step {step_id!r} exceeds its hold of {step.hold}"
            )
        remainder = step.hold - charge
        step.status = _SETTLED
        step.charged = charge
        self._reserved -= step.hold
        self._settled += charge
        self._record("settle", step_id, charge, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the step's hold without charging; return the released amount."""
        step = self._open_step(step_id, "release")
        step.status = _RELEASED
        self._reserved -= step.hold
        self._record("release", step_id, _ZERO, step.hold)
        return step.hold

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.status != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.status}")
        return step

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
