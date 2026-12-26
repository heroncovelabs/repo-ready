"""Track the cost of a multi-step workflow against a fixed budget cap.

Model
-----
Each step moves through a small state machine::

    (unknown) --reserve--> HELD --settle--> SETTLED
                            |
                            +---release---> RELEASED

* ``reserve`` places a hold; it is refused when it exceeds the available budget.
* ``settle`` books the actual charge and refunds the unused part of the hold.
  A charge above the hold is refused, so settling can never breach the cap.
* ``release`` cancels a hold without a charge and refunds all of it.

``SETTLED`` and ``RELEASED`` are terminal, and a step id can be reserved only
once per workflow.  At every point::

    available = cap - reserved - settled

Rounding
--------
All arithmetic uses :class:`decimal.Decimal`; floats are rejected.  Holds and
charges are rounded half-up to whole cents *before* any check, so the checks
and the books always agree.  The cap is rounded down to whole cents so that
rounding never raises the authorized budget.  Results do not depend on the
caller's active decimal context.

Refused operations raise and leave the balances and the audit log unchanged.
Snapshots and audit entries carry sequence numbers instead of timestamps, so
the same operations always give the same output.  A ledger is not synchronized;
callers sharing one between threads must serialize access.  Only the Python
standard library is used.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation
from enum import Enum

__all__ = [
    "AuditAction",
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateReservationError",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationReport",
    "ReservationExceededError",
    "StepRecord",
    "StepState",
    "UnreservedStepError",
    "WorkflowCostLedger",
    "render_ledger_json",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
_MAX_AMOUNT = Decimal("1E+30")
# Leaves ample headroom above _MAX_AMOUNT so that sums of cents stay exact.
_CONTEXT = Context(prec=60, traps=[InvalidOperation])


class LedgerError(ValueError):
    """Base class for every operation refused by the ledger."""


class InvalidAmountError(LedgerError):
    """An amount is malformed, negative, non-finite or too large."""


class OverBudgetError(LedgerError):
    """A reservation exceeds the budget still available."""


class DuplicateReservationError(LedgerError):
    """A step id has already been reserved in this workflow."""


class UnreservedStepError(LedgerError):
    """A step was settled or released without ever being reserved."""


class InvalidTransitionError(LedgerError):
    """A step that is already settled or released was changed again."""


class ReservationExceededError(LedgerError):
    """An actual charge is larger than the hold placed for the step."""


class StepState(str, Enum):
    """Lifecycle state of a reserved step."""

    HELD = "held"
    SETTLED = "settled"
    RELEASED = "released"


class AuditAction(str, Enum):
    """Kind of event recorded in the audit log."""

    OPEN = "open"
    RESERVE = "reserve"
    SETTLE = "settle"
    RELEASE = "release"


def _to_cents(name: str, value: object, rounding: str = ROUND_HALF_UP) -> Decimal:
    """Validate ``value`` and return it as a non-negative whole-cent Decimal."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise InvalidAmountError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise InvalidAmountError(f"{name} must be finite")
    if number < 0:
        raise InvalidAmountError(f"{name} must not be negative")
    if number > _MAX_AMOUNT:
        raise InvalidAmountError(f"{name} must not exceed {_MAX_AMOUNT}")
    # copy_abs turns a negative zero into a plain zero.
    return number.quantize(_CENTS, rounding=rounding, context=_CONTEXT).copy_abs()


def _check_step_id(step_id: object) -> None:
    """Raise unless ``step_id`` is a string with visible content."""
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id.strip():
        raise LedgerError("step_id must not be blank")


def _add(left: Decimal, right: Decimal) -> Decimal:
    """Return ``left + right`` independently of the active decimal context."""
    return _CONTEXT.add(left, right)


def _subtract(left: Decimal, right: Decimal) -> Decimal:
    """Return ``left - right`` independently of the active decimal context."""
    return _CONTEXT.subtract(left, right)


def _total(amounts: Iterable[Decimal]) -> Decimal:
    """Return the exact sum of ``amounts``, ``0.00`` when there are none."""
    result = _ZERO
    for amount in amounts:
        result = _add(result, amount)
    return result


@dataclass(frozen=True)
class BalanceSnapshot:
    """Workflow balances at one point in time.

    ``reserved`` counts active holds only and ``released`` is the running total
    refunded to the budget by settlements and cancellations.
    """

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-friendly dict with amounts rendered as strings."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class StepRecord:
    """Hold, charge and refund of one step; ``reserved`` is the original hold."""

    step_id: str
    state: StepState
    reserved: Decimal
    settled: Decimal = _ZERO
    released: Decimal = _ZERO

    @property
    def outstanding(self) -> Decimal:
        """Return the part of the hold neither charged nor refunded yet."""
        return _subtract(self.reserved, _add(self.settled, self.released))

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-friendly dict with amounts rendered as strings."""
        return {
            "step_id": self.step_id,
            "state": self.state.value,
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "outstanding": str(self.outstanding),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One accepted operation and the balances right after it.

    ``amount`` is the cap for ``open``, the hold for ``reserve``, the charge for
    ``settle`` and zero for ``release``; ``released`` is what the operation
    refunded.  ``step_id`` is ``None`` only for ``open``.
    """

    sequence: int
    action: AuditAction
    step_id: str | None
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict with amounts rendered as strings."""
        return {
            "sequence": self.sequence,
            "action": self.action.value,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Per-step records, sorted by step id, next to the ledger balances."""

    balance: BalanceSnapshot
    steps: tuple[StepRecord, ...]

    @property
    def open_steps(self) -> tuple[str, ...]:
        """Return the ids of steps whose hold is still active."""
        return tuple(step.step_id for step in self.steps if step.state is StepState.HELD)

    @property
    def is_balanced(self) -> bool:
        """Return whether the balances equal the totals of the step records."""
        balance = self.balance
        committed = _add(balance.reserved, balance.settled)
        return (
            balance.reserved == _total(step.outstanding for step in self.steps)
            and balance.settled == _total(step.settled for step in self.steps)
            and balance.released == _total(step.released for step in self.steps)
            and balance.cap == _add(committed, balance.available)
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict with amounts rendered as strings."""
        return {
            "balance": self.balance.to_dict(),
            "is_balanced": self.is_balanced,
            "open_steps": list(self.open_steps),
            "steps": [step.to_dict() for step in self.steps],
        }


class WorkflowCostLedger:
    """Budget ledger for one workflow capped at ``workflow_cap_usd``.

    Amounts accept ``Decimal``, ``int`` or numeric ``str`` values.  Any other
    type raises ``TypeError``; every other refusal raises a
    :class:`LedgerError` subclass or :class:`LedgerError` itself.
    """

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        """Open the ledger with a cap rounded down to whole cents."""
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._steps: dict[str, StepRecord] = {}
        self._audit: list[AuditEntry] = []
        self._record(AuditAction.OPEN, None, self._cap, _ZERO)

    @property
    def workflow_cap_usd(self) -> Decimal:
        """Return the budget cap in whole cents."""
        return self._cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all accepted operations in the order they were applied."""
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        committed = _add(self._reserved, self._settled)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=_subtract(self._cap, committed),
        )

    def step(self, step_id: str) -> StepRecord:
        """Return the record of a reserved step."""
        _check_step_id(step_id)
        try:
            return self._steps[step_id]
        except KeyError:
            raise UnreservedStepError(f"step {step_id!r} has no reservation") from None

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Hold ``amount_usd`` for ``step_id`` and return the audit entry."""
        _check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} was already reserved")
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"cannot reserve {amount} for step {step_id!r}: only {available} available"
            )
        self._steps[step_id] = StepRecord(step_id, StepState.HELD, amount)
        self._reserved = _add(self._reserved, amount)
        return self._record(AuditAction.RESERVE, step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge ``actual_usd`` against the hold and refund the remainder."""
        step = self._held_step(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        if actual > step.reserved:
            raise ReservationExceededError(
                f"cannot settle {actual} for step {step_id!r}: only {step.reserved} reserved"
            )
        return self._close(step, AuditAction.SETTLE, StepState.SETTLED, actual)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the hold of ``step_id`` without a charge and refund all of it."""
        step = self._held_step(step_id)
        return self._close(step, AuditAction.RELEASE, StepState.RELEASED, _ZERO)

    def reconcile(self) -> ReconciliationReport:
        """Return the balances together with every step record."""
        steps = tuple(self._steps[step_id] for step_id in sorted(self._steps))
        return ReconciliationReport(balance=self.snapshot(), steps=steps)

    def _held_step(self, step_id: str) -> StepRecord:
        """Return the record of ``step_id``, raising unless its hold is active."""
        step = self.step(step_id)
        if step.state is not StepState.HELD:
            raise InvalidTransitionError(f"step {step_id!r} is already {step.state.value}")
        return step

    def _close(
        self, step: StepRecord, action: AuditAction, state: StepState, charge: Decimal
    ) -> AuditEntry:
        """Turn an active hold into a charge plus a refund."""
        refund = _subtract(step.reserved, charge)
        self._steps[step.step_id] = replace(step, state=state, settled=charge, released=refund)
        self._reserved = _subtract(self._reserved, step.reserved)
        self._settled = _add(self._settled, charge)
        self._released = _add(self._released, refund)
        return self._record(action, step.step_id, charge, refund)

    def _record(
        self, action: AuditAction, step_id: str | None, amount: Decimal, released: Decimal
    ) -> AuditEntry:
        """Append an audit entry holding the balances after the operation."""
        entry = AuditEntry(
            sequence=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._audit.append(entry)
        return entry


def render_ledger_json(ledger: WorkflowCostLedger) -> str:
    """Render the reconciliation and audit log as JSON ending with a newline."""
    document = {
        "reconciliation": ledger.reconcile().to_dict(),
        "audit_log": [entry.to_dict() for entry in ledger.audit_log],
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"
