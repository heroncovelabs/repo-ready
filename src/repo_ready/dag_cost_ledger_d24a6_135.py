"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Model
-----
A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold; when it finishes the hold is settled against the
actual charge and any unused remainder is released back to the budget.  A hold
may also be released in full without a charge (for example a skipped step)::

    available = cap - reserved - settled

Each step moves through ``reserved -> settled`` or ``reserved -> released``
exactly once.  Reservations that would push ``reserved + settled`` past the
cap are refused, as are negative amounts, duplicate step reservations,
settlements larger than the hold, and settling or releasing a step that has
no open hold.

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` carrying a sequence number and the
balance snapshot after the operation.  Only the Python standard library is
used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for rejected ledger operations."""


class OverBudgetError(LedgerError):
    """A reservation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """A step operation is not allowed from the step's current state."""


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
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
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def released_total(self) -> Decimal:
        """Total hold amount returned to the budget by settlements and releases."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str | None:
        return self._states.get(step_id)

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
        """Place a hold for ``step_id``; refuse duplicates and over-commitment."""
        hold = _to_cents("amount", amount)
        if step_id in self._states:
            raise InvalidTransitionError(
                f"step {step_id!r} already has a reservation ({self._states[step_id]})"
            )
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = _RESERVED
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = _to_cents("actual", actual)
        hold = self._open_hold(step_id, "settle")
        if charge > hold:
            raise OverBudgetError(
                f"settling {charge} for step {step_id!r} exceeds its reservation {hold}"
            )
        remainder = hold - charge
        del self._holds[step_id]
        self._charges[step_id] = charge
        self._states[step_id] = _SETTLED
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without a charge, returning it to the budget."""
        hold = self._open_hold(step_id, "release")
        del self._holds[step_id]
        self._states[step_id] = _RELEASED
        self._released += hold
        return self._record("release", step_id, _ZERO, hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if state != _RESERVED:
            raise InvalidTransitionError(f"cannot {action} step {step_id!r}: already {state}")
        return self._holds[step_id]

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
