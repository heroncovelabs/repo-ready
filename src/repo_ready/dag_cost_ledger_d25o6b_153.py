"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` holds a workflow budget cap and tracks, per step:

- a *reservation hold* taken before the step runs (``reserve``);
- the *settled charge* actual cost recorded when the step finishes (``settle``),
  which releases any unused remainder of the hold back to the budget.

All money is :class:`decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``.  Floats are rejected so no binary rounding can leak in.

Invariants (``cap = reserved_open + settled + available``):

- ``reserved`` is the sum of holds that are still open (not yet settled);
- ``settled`` is the sum of actual charges;
- ``released`` is the sum of hold remainders returned by settlement;
- ``available = cap - reserved - settled``, never negative.

Every successful state change appends an :class:`AuditEntry` with a
sequence number, so the audit log is ordered and reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

__all__ = [
    "AuditEntry",
    "CENT",
    "DuplicateReservationError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "Snapshot",
    "StepRecord",
    "UnknownStepError",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class OverBudgetError(LedgerError):
    """A reservation would commit more than the workflow cap allows."""


class DuplicateReservationError(LedgerError):
    """A step already holds a reservation in this ledger."""


class UnknownStepError(LedgerError):
    """A step was settled without ever being reserved."""


class InvalidTransitionError(LedgerError):
    """A step was moved through an illegal state change (e.g. settled twice)."""


@dataclass(frozen=True)
class Snapshot:
    """Balance snapshot; all values are cent-quantized Decimals."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the snapshot as a dict of fixed-point strings, in a stable order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class StepRecord:
    """State of one workflow step."""

    step_id: str
    hold: Decimal
    status: str  # "reserved" or "settled"
    actual: Decimal | None = None
    released: Decimal | None = None


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger event."""

    seq: int
    action: str  # "reserve" or "settle"
    step_id: str
    amount: Decimal
    available_after: Decimal


def to_cents(value: Any, field: str) -> Decimal:
    """Convert ``value`` to a Decimal quantized to cents (ROUND_HALF_UP).

    Accepts ``Decimal``, ``int`` and ``str``.  Floats, booleans and
    unparseable or non-finite values raise :class:`LedgerError`.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{field} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        raise LedgerError(f"{field} is not a valid decimal amount: {value!r}") from None
    if not amount.is_finite():
        raise LedgerError(f"{field} must be finite, got {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _validate_step_id(step_id: Any) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError("step_id must be a non-empty string")
    return step_id.strip()


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds and settlement."""

    def __init__(self, workflow_cap_usd: Any) -> None:
        cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        if cap < _ZERO:
            raise LedgerError("workflow_cap_usd must not be negative")
        self._cap = cap
        self._steps: dict[str, StepRecord] = {}
        self._reserved = _ZERO  # sum of open holds
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step(self, step_id: str) -> StepRecord | None:
        """Return the record of ``step_id`` or ``None`` if it was never reserved."""
        return self._steps.get(_validate_step_id(step_id))

    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def snapshot(self) -> Snapshot:
        """Return the current balances."""
        return Snapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self.available(),
        )

    def _log_entry(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                available_after=self.available(),
            )
        )

    def reserve(self, step_id: Any, amount: Any) -> StepRecord:
        """Place a hold of ``amount`` for ``step_id``.

        Raises :class:`LedgerError` for a negative or malformed amount,
        :class:`DuplicateReservationError` if the step already has a hold, and
        :class:`OverBudgetError` if the hold exceeds the available budget.
        """
        sid = _validate_step_id(step_id)
        hold = to_cents(amount, "amount")
        if hold < _ZERO:
            raise LedgerError("reservation amount must not be negative")
        if sid in self._steps:
            raise DuplicateReservationError(f"step {sid!r} already has a reservation")
        if hold > self.available():
            raise OverBudgetError(
                f"reservation {hold} for {sid!r} exceeds available {self.available()}"
            )
        record = StepRecord(step_id=sid, hold=hold, status="reserved")
        self._steps[sid] = record
        self._reserved += hold
        self._log_entry("reserve", sid, hold)
        return record

    def settle(self, step_id: Any, actual: Any) -> StepRecord:
        """Record the ``actual`` charge for a reserved step and release the remainder.

        Raises :class:`UnknownStepError` if the step was never reserved,
        :class:`InvalidTransitionError` if it is already settled, and
        :class:`LedgerError` for a negative or malformed ``actual`` or an
        ``actual`` larger than the hold.
        """
        sid = _validate_step_id(step_id)
        charge = to_cents(actual, "actual")
        if charge < _ZERO:
            raise LedgerError("actual charge must not be negative")
        record = self._steps.get(sid)
        if record is None:
            raise UnknownStepError(f"step {sid!r} has no reservation to settle")
        if record.status != "reserved":
            raise InvalidTransitionError(f"step {sid!r} is already {record.status}")
        if charge > record.hold:
            raise OverBudgetError(
                f"actual {charge} for {sid!r} exceeds its reservation {record.hold}"
            )
        remainder = record.hold - charge
        self._reserved -= record.hold
        self._settled += charge
        self._released += remainder
        settled = StepRecord(
            step_id=sid,
            hold=record.hold,
            status="settled",
            actual=charge,
            released=remainder,
        )
        self._steps[sid] = settled
        self._log_entry("settle", sid, charge)
        return settled
