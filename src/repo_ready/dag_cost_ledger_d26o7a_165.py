"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` tracks one workflow's spend against a fixed
``workflow_cap_usd``.  Each step follows a strict lifecycle::

    reserve(step_id, amount)   -> step holds ``amount`` against the cap
    settle(step_id, actual)    -> ``actual`` is charged, the rest of the hold
                                  is released back to the available balance
    release(step_id)           -> the whole hold is released, nothing charged

A step can be reserved only once and leaves the ``reserved`` state exactly
once, so settling or releasing an unreserved or finished step is rejected.
The ledger never commits past its cap: ``reserved + settled <= cap`` always
holds, and a settlement may not charge more than the step's hold.

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are refused so arithmetic stays exact.  :meth:`snapshot` returns the
current balances and :attr:`audit_log` the ordered history of operations.
Only the Python standard library is used.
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
_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation would break a ledger invariant."""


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
    """Budget ledger with per-step reservation holds and settlement."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> str | None:
        return self._states.get(step_id)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> Decimal:
        """Place a hold of ``amount`` for ``step_id``; returns the rounded hold."""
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
        self._record("reserve", step_id, hold)
        return hold

    def settle(self, step_id: str, actual: Decimal | int | str) -> Decimal:
        """Charge ``actual`` against the step's hold; returns the released remainder."""
        charge = _to_cents("actual", actual)
        hold = self._take_hold(step_id, "settle")
        if charge > hold:
            raise LedgerError(
                f"settling {charge} for step {step_id!r} exceeds its reservation {hold}"
            )
        remainder = hold - charge
        self._states[step_id] = _SETTLED
        self._reserved -= hold
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        if remainder:
            self._record("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the step's hold without charging; returns the released amount."""
        hold = self._take_hold(step_id, "release")
        self._states[step_id] = _RELEASED
        self._reserved -= hold
        self._released += hold
        self._record("release", step_id, hold)
        return hold

    def _take_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {state}")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance=self.snapshot(),
            )
        )
