"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step
runs, the ledger places a reservation hold for its estimated cost; when the
step finishes the hold is settled with the actual charge and any unused
remainder is released back to the available balance.  A hold may also be
released outright when a step is cancelled.

Each step moves through ``reserved -> settled`` or ``reserved -> released``;
step ids are unique for the life of the ledger, so a step can be reserved
only once.  Committed spend (open holds plus settled charges) can never
exceed the cap::

    available = cap - reserved - settled

All money is :class:`decimal.Decimal`, rounded half-up to whole cents; floats
are rejected so balances are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` carrying the balance snapshot taken
right after it.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "InvalidTransitionError",
    "LedgerError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for rejected ledger operations."""


class BudgetExceededError(LedgerError):
    """A reservation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """A step operation is not allowed in the step's current state."""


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
    """One successful ledger operation.

    ``amount`` is the hold placed (``reserve``), the actual charge
    (``settle``) or zero (``release``); ``released`` is the part of the hold
    returned to the available balance.
    """

    seq: int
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
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds and settlement."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    @property
    def released_total(self) -> Decimal:
        """Sum of all hold remainders returned to the available balance."""
        return sum((entry.released for entry in self._log), Decimal("0.00"))

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), Decimal("0.00"))
        settled = sum(self._charges.values(), Decimal("0.00"))
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def step_state(self, step_id: str) -> str | None:
        return self._states.get(step_id)

    def reserve(self, step_id: str, amount_usd: object) -> AuditEntry:
        """Place a hold of ``amount_usd`` for a step that has not been seen."""
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._states:
            raise InvalidTransitionError(
                f"step {step_id!r} already has a reservation ({self._states[step_id]})"
            )
        available = self.snapshot().available
        if amount > available:
            raise BudgetExceededError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        self._holds[step_id] = amount
        self._states[step_id] = _RESERVED
        return self._record("reserve", step_id, amount, Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: object) -> AuditEntry:
        """Charge the actual cost against a step's hold and release the rest."""
        actual = _to_cents("actual_usd", actual_usd)
        hold = self._open_hold(step_id, "settle")
        if actual > hold:
            raise BudgetExceededError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {hold}"
            )
        del self._holds[step_id]
        self._charges[step_id] = actual
        self._states[step_id] = _SETTLED
        return self._record("settle", step_id, actual, hold - actual)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel a step's hold without charging anything."""
        hold = self._open_hold(step_id, "release")
        del self._holds[step_id]
        self._states[step_id] = _RELEASED
        return self._record("release", step_id, Decimal("0.00"), hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if state != _RESERVED:
            raise InvalidTransitionError(f"cannot {action} step {step_id!r}: already {state}")
        return self._holds[step_id]

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._log.append(entry)
        return entry
