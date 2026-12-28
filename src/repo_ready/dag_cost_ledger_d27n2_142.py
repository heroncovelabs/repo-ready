"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget:

* ``workflow_cap_usd`` - the budget cap, fixed at construction.
* per-step *holds* - amounts reserved for a step before it runs.
* *settled* charges - the actual cost a step reported when it finished.
* *released* remainders - the part of a hold returned to the budget, either
  because the step settled for less than its hold or because it was cancelled.

Rules
-----
* All arithmetic uses :class:`decimal.Decimal`; floats are rejected.
* Every amount is checked for sign *as given*, before any rounding, so a value
  such as ``-0.004`` is refused even though it would round to ``0.00``.
* Accepted amounts are rounded half-up to whole cents.
* A hold may not push ``reserved + settled`` past the cap.
* Settling a step with a charge below its hold releases the difference.
* Settling a step with a charge above its hold is accepted only if the free
  budget covers the excess; the excess is then counted in the reconciliation.
* Each step can be reserved once and then either settled or released, never
  both.

Reconciliation invariant::

    total_holds + total_excess == total_settled + total_released + open_holds

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, Optional, Tuple, Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "CENT",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "Reconciliation",
    "StepRecord",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")

AmountLike = Union[Decimal, int]


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError):
    """An amount is not a finite, non-negative Decimal (or int)."""


class BudgetExceededError(LedgerError):
    """An operation would push committed spend past the workflow cap."""


class InvalidTransitionError(LedgerError):
    """A step operation is not allowed in the step's current state."""


def to_cents(value: AmountLike, *, field: str = "amount") -> Decimal:
    """Validate a non-negative amount and round it half-up to cents.

    The sign and finiteness are checked on the raw value before quantizing.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise InvalidAmountError(f"{field} must be a Decimal or int, got {type(value).__name__}")
    raw = Decimal(value)
    if not raw.is_finite():
        raise InvalidAmountError(f"{field} must be finite")
    if raw < 0:
        raise InvalidAmountError(f"{field} must not be negative, got {raw}")
    try:
        quantized = raw.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise InvalidAmountError(f"{field} is too large to represent in cents") from exc
    # Normalise negative zero (e.g. from -0.00 inputs) to +0.00.
    return quantized + _ZERO


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time. ``available = cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> Dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, with the balances right after it."""

    seq: int
    action: str  # "reserve" | "settle" | "release"
    step_id: str
    amount: Decimal
    released: Decimal
    excess: Decimal
    snapshot: BalanceSnapshot


@dataclass(frozen=True)
class StepRecord:
    """Final state of one step."""

    step_id: str
    hold: Decimal
    status: str  # "reserved" | "settled" | "released"
    charged: Optional[Decimal]
    released: Decimal
    excess: Decimal


@dataclass(frozen=True)
class Reconciliation:
    """Totals used to check the ledger invariant."""

    total_holds: Decimal
    total_excess: Decimal
    total_settled: Decimal
    total_released: Decimal
    open_holds: Decimal
    balanced: bool


@dataclass
class _Step:
    hold: Decimal
    status: str = "reserved"
    charged: Optional[Decimal] = None
    released: Decimal = _ZERO
    excess: Decimal = _ZERO


class WorkflowCostLedger:
    """Budget ledger for one multi-step workflow."""

    def __init__(self, workflow_cap_usd: AmountLike) -> None:
        self._cap = to_cents(workflow_cap_usd, field="workflow_cap_usd")
        self._steps: Dict[str, _Step] = {}
        self._reserved = _ZERO  # sum of open holds
        self._settled = _ZERO  # sum of settled charges
        self._log: list[AuditEntry] = []

    # ------------------------------------------------------------------ state
    @property
    def cap(self) -> Decimal:
        return self._cap

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step(self, step_id: str) -> StepRecord:
        s = self._require_step(step_id)
        return StepRecord(
            step_id=step_id,
            hold=s.hold,
            status=s.status,
            charged=s.charged,
            released=s.released,
            excess=s.excess,
        )

    # ------------------------------------------------------------- operations
    def reserve(self, step_id: str, amount: AmountLike) -> BalanceSnapshot:
        """Place a hold for ``step_id``. Refused if it exceeds the free budget."""
        _check_step_id(step_id)
        hold = to_cents(amount, field="hold")
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        free = self.snapshot().available
        if hold > free:
            raise BudgetExceededError(f"hold {hold} exceeds available {free}")
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold, _ZERO, _ZERO)

    def settle(self, step_id: str, charge: AmountLike) -> BalanceSnapshot:
        """Settle an open step with its actual ``charge``.

        A charge below the hold releases the remainder. A charge above the hold
        is accepted only if the free budget covers the excess.
        """
        _check_step_id(step_id)
        actual = to_cents(charge, field="charge")
        s = self._require_open(step_id, "settle")
        released = _ZERO
        excess = _ZERO
        if actual <= s.hold:
            released = s.hold - actual
        else:
            excess = actual - s.hold
            free = self.snapshot().available
            if excess > free:
                raise BudgetExceededError(
                    f"charge {actual} exceeds hold {s.hold} by {excess}, "
                    f"but only {free} is free"
                )
        s.status = "settled"
        s.charged = actual
        s.released = released
        s.excess = excess
        self._reserved -= s.hold
        self._settled += actual
        return self._record("settle", step_id, actual, released, excess)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel an open step, returning its whole hold to the budget."""
        _check_step_id(step_id)
        s = self._require_open(step_id, "release")
        s.status = "released"
        s.released = s.hold
        self._reserved -= s.hold
        return self._record("release", step_id, s.hold, s.hold, _ZERO)

    # ----------------------------------------------------------- reconciliation
    def reconcile(self) -> Reconciliation:
        """Check ``holds + excess == settled + released + open holds``."""
        total_holds = _ZERO
        total_excess = _ZERO
        total_settled = _ZERO
        total_released = _ZERO
        open_holds = _ZERO
        for s in self._steps.values():
            total_holds += s.hold
            total_excess += s.excess
            total_released += s.released
            if s.status == "reserved":
                open_holds += s.hold
            elif s.status == "settled":
                total_settled += s.charged  # type: ignore[operator]
        balanced = (
            total_holds + total_excess == total_settled + total_released + open_holds
            and open_holds == self._reserved
            and total_settled == self._settled
        )
        return Reconciliation(
            total_holds=total_holds,
            total_excess=total_excess,
            total_settled=total_settled,
            total_released=total_released,
            open_holds=open_holds,
            balanced=balanced,
        )

    # --------------------------------------------------------------- internals
    def _require_step(self, step_id: str) -> _Step:
        try:
            return self._steps[step_id]
        except KeyError:
            raise InvalidTransitionError(f"unknown step {step_id!r}") from None

    def _require_open(self, step_id: str, action: str) -> _Step:
        s = self._require_step(step_id)
        if s.status != "reserved":
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: it is already {s.status}"
            )
        return s

    def _record(
        self,
        action: str,
        step_id: str,
        amount: Decimal,
        released: Decimal,
        excess: Decimal,
    ) -> BalanceSnapshot:
        snap = self.snapshot()
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                excess=excess,
                snapshot=snap,
            )
        )
        return snap


def _check_step_id(step_id: str) -> None:
    if not isinstance(step_id, str) or not step_id:
        raise InvalidTransitionError("step_id must be a non-empty string")
