"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`CostLedger` enforces a workflow budget cap.  Each step first
reserves a *hold* against the cap, then is *settled* with its actual charge
(or released without a charge).  Settling refunds any unused part of the hold
as a *released remainder*.

Rules (kept identical everywhere):

* All amounts are :class:`~decimal.Decimal` quantized to whole cents with
  ``ROUND_HALF_UP``.  ``float`` and ``bool`` inputs are rejected because they
  cannot represent cents exactly.  Negative amounts are rejected.
* ``reserved + settled`` may never exceed ``workflow_cap_usd``.  A reservation
  that would exceed it is refused.
* A charge at or below its hold settles normally; the difference is released.
* A charge above its hold is accepted only if the free budget
  (``available`` before the settlement) covers the excess.  The excess is
  counted separately so that reconciliation stays exact::

      holds + excess == settled + released + still_on_hold

  ``settled`` includes the excess.  A charge that the free budget cannot
  cover is refused and changes nothing.

Every successful transition appends one :class:`AuditEntry`.  There are no
timestamps, so the log and snapshots are deterministic.  Only the standard
library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Union

__all__ = [
    "AuditEntry",
    "BudgetExceededError",
    "CostLedger",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "Reconciliation",
    "ReconciliationError",
    "Snapshot",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

_STEP_RESERVED = "reserved"
_STEP_SETTLED = "settled"
_STEP_RELEASED = "released"

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for all ledger errors."""


class InvalidAmountError(LedgerError):
    """An amount is not a finite, non-negative cent amount."""


class BudgetExceededError(LedgerError):
    """A reservation or charge would go past the workflow cap."""


class InvalidTransitionError(LedgerError):
    """A step operation is not allowed in the step's current state."""


class ReconciliationError(LedgerError):
    """The ledger totals do not satisfy the reconciliation identity."""


def to_cents(value: Any, name: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded to whole cents.

    Accepts ``Decimal``, ``int`` and ``str``.  Rounds half-up to cents.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise InvalidAmountError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, int):
        number = Decimal(value)
    elif isinstance(value, str):
        try:
            number = Decimal(value.strip())
        except InvalidOperation as exc:
            raise InvalidAmountError(f"{name} is not a decimal number: {value!r}") from exc
    else:
        raise InvalidAmountError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not number.is_finite():
        raise InvalidAmountError(f"{name} must be finite")
    if number < 0:
        raise InvalidAmountError(f"{name} must not be negative: {number}")
    return number.quantize(CENT, rounding=ROUND_HALF_UP)


def _step_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidAmountError("step_id must be a non-empty string")
    return value


@dataclass(frozen=True)
class Snapshot:
    """Balance figures at one point in time (all Decimal, cents)."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition, in order."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: Snapshot


@dataclass(frozen=True)
class Reconciliation:
    """Totals used by the reconciliation identity."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    on_hold: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.on_hold


@dataclass
class _Step:
    hold: Decimal
    status: str = _STEP_RESERVED
    charge: Decimal = ZERO
    excess: Decimal = ZERO
    released: Decimal = ZERO


class CostLedger:
    """Workflow budget ledger with per-step reservation holds."""

    workflow_cap_usd: Decimal

    def __init__(self, workflow_cap_usd: AmountInput) -> None:
        self.workflow_cap_usd = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._log: list[AuditEntry] = []
        self._reserved = ZERO
        self._settled = ZERO
        self._record("open", "", ZERO)

    # -- queries -----------------------------------------------------------

    def snapshot(self) -> Snapshot:
        """Return the current cap, reserved, settled and available amounts."""
        return Snapshot(
            cap=self.workflow_cap_usd,
            reserved=self._reserved,
            settled=self._settled,
            available=self.workflow_cap_usd - self._reserved - self._settled,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return the ordered audit log."""
        return tuple(self._log)

    def step_status(self, step_id: str) -> str | None:
        """Return ``reserved``, ``settled``, ``released`` or ``None`` if unknown."""
        step = self._steps.get(step_id)
        return None if step is None else step.status

    def reconcile(self) -> Reconciliation:
        """Compute totals and verify ``holds + excess == settled + released + on_hold``.

        Raises :class:`ReconciliationError` if the identity does not hold.
        """
        holds = ZERO
        excess = ZERO
        settled = ZERO
        released = ZERO
        on_hold = ZERO
        for step in self._steps.values():
            holds += step.hold
            excess += step.excess
            if step.status == _STEP_SETTLED:
                settled += step.charge
                released += step.released
            elif step.status == _STEP_RELEASED:
                released += step.released
            else:
                on_hold += step.hold
        result = Reconciliation(holds, excess, settled, released, on_hold)
        if not result.balanced:
            raise ReconciliationError(
                f"ledger does not reconcile: holds+excess={holds + excess} "
                f"settled+released+on_hold={settled + released + on_hold}"
            )
        return result

    # -- transitions -------------------------------------------------------

    def reserve(self, step_id: str, amount: AmountInput) -> Snapshot:
        """Place a hold of ``amount`` for a new step."""
        step_id = _step_id(step_id)
        hold = to_cents(amount, "amount")
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        if self._reserved + self._settled + hold > self.workflow_cap_usd:
            raise BudgetExceededError(
                f"reserving {hold} for {step_id!r} exceeds cap {self.workflow_cap_usd}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, charge: AmountInput) -> Snapshot:
        """Settle a reserved step with its actual ``charge``.

        A charge below the hold releases the remainder.  A charge above the
        hold is accepted only if the free budget covers the excess.
        """
        step_id = _step_id(step_id)
        actual = to_cents(charge, "charge")
        step = self._require(step_id, _STEP_RESERVED, "settle")
        excess = ZERO
        if actual > step.hold:
            excess = actual - step.hold
            free = self.workflow_cap_usd - self._reserved - self._settled
            if excess > free:
                raise BudgetExceededError(
                    f"charge {actual} for {step_id!r} exceeds hold {step.hold} by {excess}; "
                    f"free budget is only {free}"
                )
            step.released = ZERO
        else:
            step.released = step.hold - actual
        step.charge = actual
        step.excess = excess
        step.status = _STEP_SETTLED
        self._reserved -= step.hold
        self._settled += actual
        return self._record("settle", step_id, actual)

    def release(self, step_id: str) -> Snapshot:
        """Cancel a reserved step and release its whole hold without a charge."""
        step_id = _step_id(step_id)
        step = self._require(step_id, _STEP_RESERVED, "release")
        step.released = step.hold
        step.status = _STEP_RELEASED
        self._reserved -= step.hold
        return self._record("release", step_id, step.hold)

    # -- internals ---------------------------------------------------------

    def _require(self, step_id: str, status: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if step.status != status:
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: it is already {step.status}"
            )
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> Snapshot:
        snap = self.snapshot()
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                snapshot=snap,
            )
        )
        return snap
