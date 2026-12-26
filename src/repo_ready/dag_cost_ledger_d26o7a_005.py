"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then either *settles* with its actual charge (any unused part of the hold is
released back to the budget) or is *released* entirely::

    reserved --settle--> settled
    reserved --release--> released

Balances always satisfy ``available = cap - reserved - settled``.  The ledger
refuses any reservation that would push ``reserved + settled`` past the cap.

All amounts are :class:`decimal.Decimal`, accepted as ``Decimal``, ``int`` or
``str`` (floats are rejected) and rounded half-up to whole cents.  Every
successful operation appends an :class:`AuditEntry` with a monotonically
increasing sequence number and the resulting :class:`BalanceSnapshot`.  Only
the Python standard library is used.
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
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for rejected ledger operations."""


class OverBudgetError(LedgerError):
    """A reservation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """An operation is not allowed in the step's current state."""


class StepState:
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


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
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    reserved: Decimal
    state: str = StepState.RESERVED
    settled: Decimal = _ZERO
    released: Decimal = _ZERO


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
    """Budget ledger tracking per-step holds, settled charges and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    @property
    def reserved(self) -> Decimal:
        return sum(
            (s.reserved for s in self._steps.values() if s.state == StepState.RESERVED),
            _ZERO,
        )

    @property
    def settled(self) -> Decimal:
        return sum((s.settled for s in self._steps.values()), _ZERO)

    @property
    def released(self) -> Decimal:
        return sum((s.released for s in self._steps.values()), _ZERO)

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self.settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self.reserved,
            settled=self.settled,
            available=self.available,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str:
        return self._get_step(step_id).state

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for a new step."""
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise OverBudgetError(
                f"reserving {hold} for step {step_id!r} exceeds available {self.available}"
            )
        self._steps[step_id] = _Step(reserved=hold)
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against a step's hold and release the remainder."""
        charge = _to_cents("actual", actual)
        step = self._require_reserved(step_id, "settle")
        if charge > step.reserved:
            raise OverBudgetError(
                f"settling {charge} for step {step_id!r} exceeds its hold of {step.reserved}"
            )
        step.state = StepState.SETTLED
        step.settled = charge
        step.released = step.reserved - charge
        return self._record("settle", step_id, charge, step.released)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a step's hold, returning all of it to the budget."""
        step = self._require_reserved(step_id, "release")
        step.state = StepState.RELEASED
        step.released = step.reserved
        return self._record("release", step_id, _ZERO, step.released)

    def _get_step(self, step_id: str) -> _Step:
        try:
            return self._steps[step_id]
        except KeyError:
            raise InvalidTransitionError(f"step {step_id!r} has no reservation") from None

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._get_step(step_id)
        if step.state != StepState.RESERVED:
            raise InvalidTransitionError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
