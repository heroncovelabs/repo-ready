"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Lifecycle
---------
A :class:`WorkflowCostLedger` is created with a ``workflow_cap_usd`` budget.
Each workflow step moves through at most one transition after reserving::

    reserve(step_id, amount)   -> step holds ``amount`` against the cap
    settle(step_id, actual)    -> ``actual`` becomes a settled charge and the
                                  unused part of the hold is released
    release(step_id)           -> the whole hold is released, nothing charged

Invariants
----------
``reserved + settled <= cap`` always holds, and ``available`` is
``cap - reserved - settled``.  Reservations that would exceed the cap, negative
amounts, duplicate step reservations, settling more than the hold, and any
transition on an unreserved or already closed step raise
:class:`CostLedgerError` without changing state.

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents; floats
are rejected so results are exact.  Every successful operation appends an
:class:`AuditEntry` with a monotonically increasing sequence number and the
balance snapshot taken right after it.  Only the Python standard library is
used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedgerError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class CostLedgerError(ValueError):
    """Raised when a ledger operation is invalid; ledger state is unchanged."""


def _to_cents(name: str, value: object) -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise CostLedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise CostLedgerError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise CostLedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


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
    snapshot: BalanceSnapshot

    def as_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "snapshot": self.snapshot.as_dict(),
        }


class WorkflowCostLedger:
    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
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
        """Return ``"reserved"``, ``"settled"``, ``"released"`` or ``None``."""
        return self._states.get(step_id)

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        if not isinstance(step_id, str) or not step_id:
            raise CostLedgerError("step_id must be a non-empty string")
        hold = _to_cents("amount", amount)
        if step_id in self._states:
            raise CostLedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise CostLedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = _RESERVED
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the hold and release the unused remainder."""
        charge = _to_cents("actual", actual)
        hold = self._open_hold(step_id, "settle")
        if charge > hold:
            raise CostLedgerError(
                f"settling {charge} for step {step_id!r} exceeds its hold of {hold}"
            )
        remainder = hold - charge
        self._states[step_id] = _SETTLED
        self._reserved -= hold
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        return self._record("release", step_id, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the hold for ``step_id`` without charging anything."""
        hold = self._open_hold(step_id, "release")
        self._states[step_id] = _RELEASED
        self._reserved -= hold
        self._released += hold
        return self._record("release", step_id, hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise CostLedgerError(f"cannot {action} unreserved step {step_id!r}")
        if state != _RESERVED:
            raise CostLedgerError(f"cannot {action} step {step_id!r}: already {state}")
        return self._holds[step_id]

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
