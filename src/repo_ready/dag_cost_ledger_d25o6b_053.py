"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowLedger` holds a workflow budget cap.  Each step first
reserves a hold; the hold is then either settled with the actual charge or
released in full.

Rules
-----
* Amounts are :class:`decimal.Decimal` (ints and strings are converted);
  floats, booleans and non-finite values are rejected.  Amounts are rounded
  half-up to whole cents on entry, so every stored value is exact.
* ``reserve`` refuses a hold that would push ``reserved + settled`` past the
  cap.  A step id can be reserved only once, ever.
* ``settle`` with an actual charge ``<=`` the hold settles the charge and
  releases the remainder (a partial refund).
* ``settle`` with an actual charge ``>`` the hold is accepted only when the
  excess fits in the free budget ``cap - reserved - settled``.  The excess is
  counted as part of the settled charge.
* ``release`` cancels a step that never ran and releases its whole hold.
* Refused operations leave the ledger unchanged.

Reconciliation
--------------
Every hold ever reserved, plus every excess, equals what was settled, released
or is still open::

    holds + excess = settled + released + still_on_hold

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateStepError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "Reconciliation",
    "StepState",
    "WorkflowLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for every refused ledger operation."""


class OverBudgetError(LedgerError):
    """An operation would commit more than the workflow cap allows."""


class InvalidTransitionError(LedgerError):
    """An operation is not valid for the step's current state."""


class DuplicateStepError(InvalidTransitionError):
    """A step id was reserved more than once."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    excess: Decimal


@dataclass(frozen=True)
class Reconciliation:
    holds_total: Decimal
    excess_total: Decimal
    settled_total: Decimal
    released_total: Decimal
    open_total: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds_total + self.excess_total == (
            self.settled_total + self.released_total + self.open_total
        )


@dataclass
class _Step:
    hold: Decimal
    state: StepState = StepState.RESERVED
    actual: Decimal = _ZERO
    released: Decimal = _ZERO
    excess: Decimal = _ZERO


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite, got {value!r}")
    try:
        return number.quantize(_CENTS, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise LedgerError(f"{name} is too large: {value!r}") from None


def _non_negative(name: str, value: object) -> Decimal:
    number = _to_cents(name, value)
    if number < 0:
        raise LedgerError(f"{name} must not be negative, got {number}")
    return number


def _step_id(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"step_id must be a str, got {type(value).__name__}")
    if not value.strip():
        raise LedgerError("step_id must not be empty")
    return value


class WorkflowLedger:
    """Budget cap with per-step holds, settlements, releases and an audit log."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _non_negative("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._log: list[AuditEntry] = []

    # ------------------------------------------------------------------ state
    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def state_of(self, step_id: str) -> StepState | None:
        step = self._steps.get(step_id)
        return None if step is None else step.state

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def _record(self, action: str, step_id: str, amount: Decimal,
                released: Decimal = _ZERO, excess: Decimal = _ZERO) -> None:
        self._log.append(AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            excess=excess,
        ))

    def _open_step(self, step_id: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"step {step_id!r} has no reservation")
        if step.state is not StepState.RESERVED:
            raise InvalidTransitionError(
                f"step {step_id!r} is already {step.state.value}"
            )
        return step

    # ------------------------------------------------------------ transitions
    def reserve(self, step_id: str, amount: object) -> None:
        step_id = _step_id(step_id)
        hold = _non_negative("amount", amount)
        if step_id in self._steps:
            raise DuplicateStepError(f"step {step_id!r} is already reserved")
        available = self._cap - self._reserved - self._settled
        if hold > available:
            raise OverBudgetError(
                f"hold {hold} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> None:
        step_id = _step_id(step_id)
        charge = _non_negative("actual", actual)
        step = self._open_step(step_id)
        excess = _ZERO
        released = _ZERO
        if charge > step.hold:
            excess = charge - step.hold
            free = self._cap - self._reserved - self._settled
            if excess > free:
                raise OverBudgetError(
                    f"charge {charge} for step {step_id!r} exceeds hold {step.hold} "
                    f"by {excess}, free budget is {free}"
                )
        else:
            released = step.hold - charge

        self._reserved -= step.hold
        self._settled += charge
        step.state = StepState.SETTLED
        step.actual = charge
        step.released = released
        step.excess = excess
        self._record("settle", step_id, charge, released=released, excess=excess)

    def release(self, step_id: str) -> None:
        step_id = _step_id(step_id)
        step = self._open_step(step_id)
        self._reserved -= step.hold
        step.state = StepState.RELEASED
        step.released = step.hold
        self._record("release", step_id, step.hold, released=step.hold)

    # --------------------------------------------------------- reconciliation
    def reconcile(self) -> Reconciliation:
        holds = _ZERO
        excess = _ZERO
        settled = _ZERO
        released = _ZERO
        still_open = _ZERO
        for step in self._steps.values():
            holds += step.hold
            excess += step.excess
            if step.state is StepState.SETTLED:
                settled += step.actual
            elif step.state is StepState.RELEASED:
                pass
            else:
                still_open += step.hold
            released += step.released
        return Reconciliation(
            holds_total=holds,
            excess_total=excess,
            settled_total=settled,
            released_total=released,
            open_total=still_open,
        )
