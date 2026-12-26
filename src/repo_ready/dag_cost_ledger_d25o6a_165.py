"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget, ``workflow_cap_usd``.  Before a step runs it
places a *hold* (reservation) against that budget; when it finishes the hold
is *settled* with the actual charge and any unused remainder is *released*
back to the available balance.  A hold may also be released outright when a
step is cancelled.

Invariants::

    available = cap - reserved - settled >= 0

All amounts are :class:`decimal.Decimal` values rounded half-up to whole
cents.  Floats are rejected so results are exact and deterministic.  Every
successful operation appends an :class:`AuditEntry` carrying a monotonically
increasing sequence number and the balance snapshot after the operation.
Only the Python standard library is used.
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
    "StepState",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Base class for rejected ledger operations."""


class OverBudgetError(LedgerError):
    """A reservation would commit more than the workflow cap allows."""


class InvalidTransitionError(LedgerError):
    """A step operation is not valid for the step's current state."""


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
class StepState:
    step_id: str
    status: str
    hold: Decimal
    charged: Decimal
    released: Decimal


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


class WorkflowCostLedger:
    """Track holds, settled charges and released remainders for one workflow."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, StepState] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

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

    def step(self, step_id: str) -> StepState:
        try:
            return self._steps[step_id]
        except KeyError:
            raise InvalidTransitionError(f"step {step_id!r} has no reservation") from None

    def reserve(self, step_id: str, amount: object) -> StepState:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        if not isinstance(step_id, str) or not step_id:
            raise ValueError("step_id must be a non-empty string")
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise OverBudgetError(
                f"reserving {hold} for {step_id!r} exceeds available {self.available}"
            )
        state = StepState(step_id, RESERVED, hold, Decimal("0.00"), Decimal("0.00"))
        self._steps[step_id] = state
        self._reserved += hold
        self._record("reserve", step_id, hold)
        return state

    def settle(self, step_id: str, actual: object) -> StepState:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = _to_cents("actual", actual)
        current = self._require_reserved(step_id, "settle")
        if charge > current.hold:
            raise OverBudgetError(
                f"actual charge {charge} for {step_id!r} exceeds its hold {current.hold}"
            )
        remainder = current.hold - charge
        state = StepState(step_id, SETTLED, current.hold, charge, remainder)
        self._steps[step_id] = state
        self._reserved -= current.hold
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        if remainder:
            self._record("release_remainder", step_id, remainder)
        return state

    def release(self, step_id: str) -> StepState:
        """Cancel the step's hold, returning the whole amount to available."""
        current = self._require_reserved(step_id, "release")
        state = StepState(step_id, RELEASED, current.hold, Decimal("0.00"), current.hold)
        self._steps[step_id] = state
        self._reserved -= current.hold
        self._released += current.hold
        self._record("release", step_id, current.hold)
        return state

    def _require_reserved(self, step_id: str, action: str) -> StepState:
        current = self.step(step_id)
        if current.status != RESERVED:
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: it is already {current.status}"
            )
        return current

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._audit.append(
            AuditEntry(len(self._audit) + 1, action, step_id, amount, self.snapshot())
        )
