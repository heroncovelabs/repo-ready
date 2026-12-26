"""Exact-Decimal cost ledger for multi-step workflows.

Lifecycle
---------
Each workflow step moves through a one-way lifecycle::

    (unknown) --reserve--> RESERVED --settle---> SETTLED
                                    --release--> RELEASED

``reserve`` places a hold against the workflow cap, ``settle`` replaces the
hold with the actual charge and refunds the unused remainder, and ``release``
cancels the hold without charging.  ``SETTLED`` and ``RELEASED`` are terminal,
and a step id can be reserved only once per ledger.

Invariants
----------
After every operation::

    available = cap - reserved - settled    and    available >= 0

A charge may not exceed its hold, so settling can never breach the cap.
Refused operations raise and leave balances, steps and audit log unchanged.

Rounding
--------
Amounts are :class:`decimal.Decimal` rounded half-up to cents on entry; floats
are rejected.  The cap is rounded *down* to cents so that rounding never lets a
workflow spend more than its stated budget.  Arithmetic uses private decimal
contexts, so results do not depend on the caller's ambient context.

Audit entries are numbered from 1 and contain no timestamps or random ids:
the same operations always produce the same output.  A ledger is not
synchronized; callers sharing one between threads must hold their own lock.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import (
    ROUND_DOWN,
    ROUND_HALF_UP,
    Context,
    Decimal,
    InvalidOperation,
)
from enum import Enum

__all__ = [
    "AuditEntry",
    "AuditEvent",
    "BalanceSnapshot",
    "DuplicateReservationError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationReport",
    "SettlementExceedsHoldError",
    "StepRecord",
    "StepStatus",
    "UnreservedStepError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
# Amounts are limited to 28 significant digits; totals get ample headroom so
# that sums of accepted amounts are always exact.
_AMOUNT_CONTEXT = Context(prec=28, traps=[InvalidOperation])
_TOTAL_CONTEXT = Context(prec=60, traps=[InvalidOperation])


class LedgerError(ValueError):
    """Base class for operations refused by the ledger's current state."""


class OverBudgetError(LedgerError):
    """A reservation is larger than the available balance."""


class DuplicateReservationError(LedgerError):
    """A step id has already been reserved in this ledger."""


class UnreservedStepError(LedgerError):
    """A step was settled, released or looked up without being reserved."""


class InvalidTransitionError(LedgerError):
    """A step that is already settled or released was changed again."""


class SettlementExceedsHoldError(LedgerError):
    """An actual charge is larger than the step's reservation hold."""


class StepStatus(str, Enum):
    """Lifecycle state of a step."""

    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


class AuditEvent(str, Enum):
    """Kind of operation recorded in the audit log."""

    OPEN = "open"
    RESERVE = "reserve"
    SETTLE = "settle"
    RELEASE = "release"


@dataclass(frozen=True)
class BalanceSnapshot:
    """Immutable workflow balances, all in USD with two decimal places.

    ``released`` is the running total returned from holds.  It is
    informational: released funds are already part of ``available``.
    """

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal
    released: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-friendly dict with amounts rendered as strings."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
            "released": str(self.released),
        }


@dataclass(frozen=True)
class StepRecord:
    """State of one step; ``hold`` is the amount originally reserved."""

    step_id: str
    status: StepStatus
    hold: Decimal
    settled: Decimal = _ZERO
    released: Decimal = _ZERO

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-friendly dict with amounts rendered as strings."""
        return {
            "step_id": self.step_id,
            "status": self.status.value,
            "hold": str(self.hold),
            "settled": str(self.settled),
            "released": str(self.released),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One applied operation and the balances immediately after it.

    ``amount`` is the cap for ``open``, the hold for ``reserve``, the actual
    charge for ``settle`` and zero for ``release``.  ``released`` is the
    amount this operation returned to the available balance.
    """

    sequence: int
    event: AuditEvent
    step_id: str | None
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict with amounts rendered as strings."""
        return {
            "sequence": self.sequence,
            "event": self.event.value,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Hold-versus-actual view of every step, ordered by step id."""

    balance: BalanceSnapshot
    steps: tuple[StepRecord, ...]
    open_step_ids: tuple[str, ...]

    @property
    def is_reconciled(self) -> bool:
        """Return ``True`` when no reservation hold is outstanding."""
        return not self.open_step_ids

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict with amounts rendered as strings."""
        return {
            "is_reconciled": self.is_reconciled,
            "balance": self.balance.to_dict(),
            "steps": [step.to_dict() for step in self.steps],
            "open_step_ids": list(self.open_step_ids),
        }


def _to_cents(name: str, value: object, rounding: str = ROUND_HALF_UP) -> Decimal:
    """Validate ``value`` as a non-negative amount and round it to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    try:
        cents = number.quantize(_CENTS, rounding=rounding, context=_AMOUNT_CONTEXT)
    except InvalidOperation:
        raise ValueError(f"{name} is too large to represent exactly in cents") from None
    return cents.copy_abs()  # Normalizes negative zero.


def _validate_step_id(step_id: object) -> str:
    """Return ``step_id`` if it is a non-blank string, otherwise raise."""
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id.strip():
        raise ValueError("step_id must not be blank")
    return step_id


class WorkflowCostLedger:
    """Track holds, charges and refunds for one workflow under a fixed cap.

    Amounts accept ``Decimal``, ``int`` or numeric ``str`` values.  Invalid
    types raise ``TypeError``; negative, non-finite or malformed amounts raise
    ``ValueError``; operations the current state forbids raise a
    :class:`LedgerError` subclass.
    """

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        """Open a ledger whose total commitments may not exceed the cap."""
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._steps: dict[str, StepRecord] = {}
        self._audit: list[AuditEntry] = []
        self._record(AuditEvent.OPEN, None, self._cap, _ZERO)

    @property
    def workflow_cap_usd(self) -> Decimal:
        """Return the workflow budget cap in USD."""
        return self._cap

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> StepRecord:
        """Place a hold of ``amount_usd`` for ``step_id``.

        Raises :class:`DuplicateReservationError` if the step was ever
        reserved and :class:`OverBudgetError` if the hold does not fit.
        """
        step_id = _validate_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        existing = self._steps.get(step_id)
        if existing is not None:
            raise DuplicateReservationError(
                f"step {step_id!r} was already reserved (status: {existing.status.value})"
            )
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"cannot reserve {amount} for step {step_id!r}: only {available} "
                f"available of cap {self._cap}"
            )
        record = StepRecord(step_id, StepStatus.RESERVED, amount)
        self._steps[step_id] = record
        self._reserved = _TOTAL_CONTEXT.add(self._reserved, amount)
        self._record(AuditEvent.RESERVE, step_id, amount, _ZERO)
        return record

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> StepRecord:
        """Charge ``actual_usd`` and refund the rest of the step's hold.

        Raises :class:`UnreservedStepError` for an unknown step,
        :class:`InvalidTransitionError` for an already closed one and
        :class:`SettlementExceedsHoldError` if the charge exceeds the hold.
        """
        step_id = _validate_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        hold = self._open_step(step_id, "settle").hold
        if actual > hold:
            raise SettlementExceedsHoldError(
                f"cannot settle {actual} for step {step_id!r}: hold is only {hold}"
            )
        return self._close(step_id, hold, actual, StepStatus.SETTLED, AuditEvent.SETTLE)

    def release(self, step_id: str) -> StepRecord:
        """Cancel the step's hold without charging and refund it in full.

        Raises :class:`UnreservedStepError` for an unknown step and
        :class:`InvalidTransitionError` for an already closed one.
        """
        step_id = _validate_step_id(step_id)
        hold = self._open_step(step_id, "release").hold
        return self._close(step_id, hold, _ZERO, StepStatus.RELEASED, AuditEvent.RELEASE)

    def step(self, step_id: str) -> StepRecord:
        """Return the record for ``step_id`` or raise :class:`UnreservedStepError`."""
        step_id = _validate_step_id(step_id)
        record = self._steps.get(step_id)
        if record is None:
            raise UnreservedStepError(f"step {step_id!r} has no reservation")
        return record

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        committed = _TOTAL_CONTEXT.add(self._reserved, self._settled)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=_TOTAL_CONTEXT.subtract(self._cap, committed),
            released=self._released,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return every applied operation in the order it happened."""
        return tuple(self._audit)

    def reconcile(self) -> ReconciliationReport:
        """Compare holds with actual charges and list holds still open."""
        steps = tuple(self._steps[step_id] for step_id in sorted(self._steps))
        return ReconciliationReport(
            balance=self.snapshot(),
            steps=steps,
            open_step_ids=tuple(
                step.step_id for step in steps if step.status is StepStatus.RESERVED
            ),
        )

    def _open_step(self, step_id: str, action: str) -> StepRecord:
        """Return the step's record, requiring its hold to be outstanding."""
        record = self.step(step_id)
        if record.status is not StepStatus.RESERVED:
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: it is already {record.status.value}"
            )
        return record

    def _close(
        self,
        step_id: str,
        hold: Decimal,
        charge: Decimal,
        status: StepStatus,
        event: AuditEvent,
    ) -> StepRecord:
        """Replace an open hold with ``charge`` and refund the remainder."""
        refund = _TOTAL_CONTEXT.subtract(hold, charge)
        record = StepRecord(step_id, status, hold, settled=charge, released=refund)
        self._steps[step_id] = record
        self._reserved = _TOTAL_CONTEXT.subtract(self._reserved, hold)
        self._settled = _TOTAL_CONTEXT.add(self._settled, charge)
        self._released = _TOTAL_CONTEXT.add(self._released, refund)
        self._record(event, step_id, charge, refund)
        return record

    def _record(
        self, event: AuditEvent, step_id: str | None, amount: Decimal, released: Decimal
    ) -> None:
        """Append an audit entry carrying the balances after the operation."""
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                event=event,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=self.snapshot(),
            )
        )
