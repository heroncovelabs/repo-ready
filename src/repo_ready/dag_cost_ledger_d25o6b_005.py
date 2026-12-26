"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Model
-----
* ``workflow_cap_usd`` is the total budget for the workflow.
* Each step first gets a *hold* (``reserve``). Holds count against the budget.
* A step is settled once (``settle``) with its actual charge. A charge at or
  below its hold releases the remainder back to the budget. A charge above its
  hold is accepted only when the free budget covers the excess; the excess is
  then counted as spend and recorded in the reconciliation.

Reconciliation identity (always holds, see :meth:`CostLedger.reconcile`)::

    holds + excess == settled + released + on_hold

Amounts are ``Decimal`` values quantized to whole cents with ``ROUND_HALF_UP``.
Floats are refused so no binary floating point ever enters the arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Optional, Tuple, Union

__all__ = [
    "CENT",
    "LedgerError",
    "InvalidAmountError",
    "DuplicateStepError",
    "UnknownStepError",
    "OverBudgetError",
    "BalanceSnapshot",
    "Reconciliation",
    "AuditEntry",
    "CostLedger",
    "to_cents",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError):
    """An amount is not a finite, non-negative decimal value."""


class DuplicateStepError(LedgerError):
    """A step already has (or had) a reservation."""


class UnknownStepError(LedgerError):
    """The step has no open reservation to act on."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap allows."""


def to_cents(value: AmountInput) -> Decimal:
    """Convert ``value`` to a Decimal quantized to cents (ROUND_HALF_UP).

    Floats, booleans and non-finite values are refused.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(f"amount must be Decimal, int or str, not {type(value).__name__}")
    try:
        dec = Decimal(value) if not isinstance(value, Decimal) else value
        if not dec.is_finite():
            raise InvalidAmountError("amount must be finite")
        return dec.quantize(CENT, rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError) as exc:
        raise InvalidAmountError(f"invalid amount: {value!r}") from exc


def _non_negative(value: AmountInput, label: str) -> Decimal:
    amount = to_cents(value)
    if amount < 0:
        raise InvalidAmountError(f"{label} must not be negative: {amount}")
    return amount


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position at a point in time (all Decimal, cent precision)."""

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
class Reconciliation:
    """Totals used to check ``holds + excess == settled + released + on_hold``."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    on_hold: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.on_hold


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition, in the order it happened."""

    seq: int
    action: str  # "reserve" | "settle"
    step_id: str
    amount: Decimal
    released: Decimal
    excess: Decimal
    snapshot: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    status: str  # "reserved" | "settled"
    charged: Optional[Decimal] = None


class CostLedger:
    """Workflow budget ledger. Not thread-safe.

    ``reserve`` places a hold, ``settle`` records the actual charge and
    releases any remainder. Every successful transition appends an
    :class:`AuditEntry`; refused operations raise and leave no trace.
    """

    def __init__(self, workflow_cap_usd: AmountInput) -> None:
        self._cap = _non_negative(workflow_cap_usd, "workflow_cap_usd")
        self._steps: Dict[str, _Step] = {}
        self._order: List[str] = []
        self._holds_total = _ZERO  # every hold ever placed
        self._settled_total = _ZERO  # every actual charge
        self._released_total = _ZERO  # every remainder returned
        self._excess_total = _ZERO  # charges above their hold
        self._log: List[AuditEntry] = []

    # ----- queries -------------------------------------------------------
    @property
    def cap(self) -> Decimal:
        return self._cap

    def _on_hold(self) -> Decimal:
        return sum((s.hold for s in self._steps.values() if s.status == "reserved"), _ZERO)

    def snapshot(self) -> BalanceSnapshot:
        reserved = self._on_hold()
        settled = self._settled_total
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def available(self) -> Decimal:
        return self.snapshot().available

    def reconcile(self) -> Reconciliation:
        return Reconciliation(
            holds=self._holds_total,
            excess=self._excess_total,
            settled=self._settled_total,
            released=self._released_total,
            on_hold=self._on_hold(),
        )

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_status(self, step_id: str) -> Optional[str]:
        step = self._steps.get(step_id)
        return None if step is None else step.status

    # ----- transitions ---------------------------------------------------
    @staticmethod
    def _check_step_id(step_id: str) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _record(self, action: str, step_id: str, amount: Decimal,
                released: Decimal, excess: Decimal) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            excess=excess,
            snapshot=self.snapshot(),
        )
        self._log.append(entry)
        return entry

    def reserve(self, step_id: str, amount: AmountInput) -> AuditEntry:
        """Place a hold of ``amount`` for a new step."""
        self._check_step_id(step_id)
        hold = _non_negative(amount, "reservation")
        if step_id in self._steps:
            raise DuplicateStepError(f"step already reserved: {step_id}")
        if hold > self.available():
            raise OverBudgetError(
                f"reservation {hold} for {step_id} exceeds available {self.available()}"
            )
        self._steps[step_id] = _Step(hold=hold, status="reserved")
        self._order.append(step_id)
        self._holds_total += hold
        return self._record("reserve", step_id, hold, _ZERO, _ZERO)

    def settle(self, step_id: str, charge: AmountInput) -> AuditEntry:
        """Record the actual ``charge`` for a reserved step and close it.

        charge < hold : remainder is released to the budget.
        charge == hold: nothing is released.
        charge > hold : the excess must fit in the free budget; it is counted
                        as spend and reported in the reconciliation.
        """
        self._check_step_id(step_id)
        actual = _non_negative(charge, "charge")
        step = self._steps.get(step_id)
        if step is None:
            raise UnknownStepError(f"step has no reservation: {step_id}")
        if step.status != "reserved":
            raise UnknownStepError(f"step already settled: {step_id}")
        excess = _ZERO
        released = _ZERO
        if actual > step.hold:
            excess = actual - step.hold
            # The step's hold stays committed while the excess is added, so the
            # excess must fit in the currently available budget.
            free = self.available()
            if excess > free:
                raise OverBudgetError(
                    f"excess {excess} for {step_id} exceeds free budget {free}"
                )
        else:
            released = step.hold - actual
        step.status = "settled"
        step.charged = actual
        self._settled_total += actual
        self._released_total += released
        self._excess_total += excess
        return self._record("settle", step_id, actual, released, excess)
