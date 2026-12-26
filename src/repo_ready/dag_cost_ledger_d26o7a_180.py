"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap in USD.  Each step first *reserves* a hold, then
is either *settled* with its actual charge or *released* without a charge.

Model
-----
For the workflow::

    reserved  = sum of holds of steps that are still open
    settled   = sum of actual charges of settled steps
    available = cap - reserved - settled

Rules:

* A reservation is refused when its amount exceeds ``available``.
* Settling a step with an actual charge at or below its hold refunds the
  remainder (``hold - actual``) as *released*.
* A charge above its hold (an *overage* / excess) is accepted only when the
  free budget covers the excess (``actual - hold <= available``); otherwise the
  settlement is refused and the ledger is left unchanged.  Accepted excess is
  counted in ``excess_total`` and is also part of ``settled``.

Reconciliation invariant, checked by :meth:`WorkflowCostLedger.reconcile`::

    holds_total + excess_total == settled_total + released_total + on_hold

Every amount is a :class:`decimal.Decimal` quantized to cents with
ROUND_HALF_UP.  ``float`` inputs are rejected.  Only the standard library is
used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Literal

__all__ = [
    "BalanceSnapshot",
    "BudgetExceededError",
    "DuplicateStepError",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerEntry",
    "LedgerError",
    "Reconciliation",
    "WorkflowCostLedger",
]

_CENT = Decimal("0.01")
_ZERO = Decimal("0.00")

Action = Literal["reserve", "settle", "release"]


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError):
    """An amount or cap is not a finite, non-negative Decimal value."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the workflow cap allows."""


class InvalidTransitionError(LedgerError):
    """A step operation is not valid for the step's current state."""


class DuplicateStepError(InvalidTransitionError):
    """A step already has a reservation (open or closed)."""


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(
            f"{name} must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        number = Decimal(value)
    except (InvalidOperation, TypeError, ValueError):
        raise InvalidAmountError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise InvalidAmountError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise InvalidAmountError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENT, rounding=ROUND_HALF_UP)


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise InvalidAmountError(f"step_id must be a non-empty string, got {step_id!r}")
    return step_id


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balance of a workflow at one point in its history (all cents)."""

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
class LedgerEntry:
    """One ordered audit log record."""

    seq: int
    action: Action
    step_id: str
    hold: Decimal
    charged: Decimal
    released: Decimal
    excess: Decimal
    snapshot: BalanceSnapshot


@dataclass(frozen=True)
class Reconciliation:
    """Totals used to check the ledger invariant."""

    holds_total: Decimal
    excess_total: Decimal
    settled_total: Decimal
    released_total: Decimal
    on_hold: Decimal

    @property
    def left(self) -> Decimal:
        return self.holds_total + self.excess_total

    @property
    def right(self) -> Decimal:
        return self.settled_total + self.released_total + self.on_hold

    @property
    def balanced(self) -> bool:
        return self.left == self.right


@dataclass
class _Step:
    hold: Decimal
    state: Literal["reserved", "settled", "released"] = "reserved"


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow.  Operations are all-or-nothing."""

    workflow_id: str
    workflow_cap_usd: Decimal
    _steps: dict[str, _Step] = field(default_factory=dict, init=False, repr=False)
    _log: list[LedgerEntry] = field(default_factory=list, init=False, repr=False)
    _reserved: Decimal = field(default=_ZERO, init=False, repr=False)
    _settled: Decimal = field(default=_ZERO, init=False, repr=False)
    _holds_total: Decimal = field(default=_ZERO, init=False, repr=False)
    _excess_total: Decimal = field(default=_ZERO, init=False, repr=False)
    _released_total: Decimal = field(default=_ZERO, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.workflow_id, str) or not self.workflow_id.strip():
            raise InvalidAmountError("workflow_id must be a non-empty string")
        self.workflow_cap_usd = _to_cents("workflow_cap_usd", self.workflow_cap_usd)

    # ----- queries -------------------------------------------------------

    def available(self) -> Decimal:
        return self.workflow_cap_usd - self._reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self.workflow_cap_usd,
            reserved=self._reserved,
            settled=self._settled,
            available=self.available(),
        )

    def audit_log(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._log)

    def reconcile(self) -> Reconciliation:
        return Reconciliation(
            holds_total=self._holds_total,
            excess_total=self._excess_total,
            settled_total=self._settled,
            released_total=self._released_total,
            on_hold=self._reserved,
        )

    # ----- transitions ---------------------------------------------------

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold for ``step_id``.  Returns the hold in cents."""
        _check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise DuplicateStepError(f"step {step_id!r} already has a reservation")
        if hold > self.available():
            raise BudgetExceededError(
                f"hold {hold} for step {step_id!r} exceeds available {self.available()}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        self._holds_total += hold
        self._record("reserve", step_id, hold, _ZERO, _ZERO, _ZERO)
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the hold of ``step_id``.

        Returns the amount released back to the budget (hold minus actual, or
        zero when the charge reaches or exceeds the hold).
        """
        _check_step_id(step_id)
        charge = _to_cents("actual", actual)
        step = self._open_step(step_id, "settle")
        hold = step.hold
        excess = _ZERO
        released = _ZERO
        if charge > hold:
            excess = charge - hold
            if excess > self.available():
                raise BudgetExceededError(
                    f"charge {charge} for step {step_id!r} exceeds hold {hold} "
                    f"by {excess}, more than available {self.available()}"
                )
        else:
            released = hold - charge

        step.state = "settled"
        self._reserved -= hold
        self._settled += charge
        self._excess_total += excess
        self._released_total += released
        self._record("settle", step_id, hold, charge, released, excess)
        return released

    def release(self, step_id: str) -> Decimal:
        """Cancel an open hold without any charge.  Returns the released hold."""
        _check_step_id(step_id)
        step = self._open_step(step_id, "release")
        hold = step.hold
        step.state = "released"
        self._reserved -= hold
        self._released_total += hold
        self._record("release", step_id, hold, _ZERO, hold, _ZERO)
        return hold

    # ----- internals -----------------------------------------------------

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != "reserved":
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: already {step.state}"
            )
        return step

    def _record(
        self,
        action: Action,
        step_id: str,
        hold: Decimal,
        charged: Decimal,
        released: Decimal,
        excess: Decimal,
    ) -> None:
        self._log.append(
            LedgerEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                hold=hold,
                charged=charged,
                released=released,
                excess=excess,
                snapshot=self.snapshot(),
            )
        )
