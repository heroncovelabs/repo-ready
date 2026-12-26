"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Model
-----
A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a *reservation hold* for its estimated cost; once it finishes the
step is *settled* at its actual charge and any unused part of the hold is
*released* back to the workflow.  A hold may also be released in full when a
step is cancelled.  At all times::

    available = cap - reserved - settled

and a reservation is refused if it would make ``available`` negative.

Each step id is used once and moves through ``reserved -> settled`` or
``reserved -> released``; any other transition raises :class:`LedgerError`.

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents.
Floats and booleans are rejected so results are exact and deterministic.
Every successful operation appends an :class:`AuditEntry` carrying a
:class:`BalanceSnapshot` taken right after the change.  Only the Python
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

_CENT = Decimal("0.01")
_ZERO = Decimal("0.00")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts, budget overruns, or invalid transitions."""


def to_cents(value: object, *, name: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} must be a Decimal, int, or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"{name} must be finite, got {value!r}")
    if amount < 0:
        raise LedgerError(f"{name} must not be negative, got {value!r}")
    return amount.quantize(_CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Workflow balances at one point in time."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return the balances as strings in a fixed key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ledger operation, numbered in the order it was applied."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


class WorkflowCostLedger:
    """Track reservation holds, settled charges, and releases against a cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, name="workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all audit entries in the order they were recorded."""
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def step_state(self, step_id: str) -> str | None:
        """Return ``reserved``, ``settled``, ``released``, or ``None`` if unknown."""
        return self._states.get(step_id)

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id``."""
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation ({self._states[step_id]})")
        hold = to_cents(amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = _RESERVED
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` for ``step_id`` and release the rest of its hold."""
        hold = self._open_hold(step_id, "settle")
        charge = to_cents(actual, name="actual")
        if charge > hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its reservation {hold}"
            )
        remainder = hold - charge
        self._states[step_id] = _SETTLED
        self._reserved -= hold
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        return self._record("release", step_id, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel ``step_id`` and release its whole hold."""
        hold = self._open_hold(step_id, "release")
        self._states[step_id] = _RELEASED
        self._reserved -= hold
        self._released += hold
        return self._record("release", step_id, hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {state}")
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
