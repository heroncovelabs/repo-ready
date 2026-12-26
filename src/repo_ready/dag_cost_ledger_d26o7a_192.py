"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Money model
-----------
All amounts are :class:`decimal.Decimal` values quantized to whole cents
using ``ROUND_HALF_UP``. ``float`` inputs are refused so that no binary
rounding error can enter the ledger.

Each workflow has a ``workflow_cap_usd`` budget. Each step is funded by a
*hold* placed with :meth:`CostLedger.reserve`. A hold is closed exactly once,
either by :meth:`CostLedger.settle` (the actual charge) or by
:meth:`CostLedger.release` (the whole hold is returned).

Settlement rules
----------------
* ``actual <= hold``: the step is charged ``actual`` and the remainder
  ``hold - actual`` is released back to the budget (a partial refund).
* ``actual > hold``: the overage ``actual - hold`` is accepted only if the
  free budget covers it, i.e. ``available + hold >= actual``. Otherwise the
  charge is refused and the step stays open. An accepted overage is counted
  as ``excess`` in the reconciliation.

Balances
--------
* ``reserved``  = sum of currently open holds
* ``settled``   = sum of all actual charges (overage included)
* ``available`` = ``cap - reserved - settled``

Invariant: ``reserved + settled <= cap`` after every operation.

Reconciliation identity (checked by :meth:`CostLedger.reconcile`)::

    holds + excess = settled + released + reserved

where ``holds`` is the sum of every hold ever placed, ``excess`` the sum of
accepted overages, and ``released`` the sum of every returned remainder.

Every successful operation appends one entry to the ordered audit log.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Optional, Union

__all__ = [
    "AuditEntry",
    "CostLedger",
    "InsufficientBudgetError",
    "LedgerError",
    "Reconciliation",
    "Snapshot",
    "quantize_cents",
]

CENT = Decimal("0.01")

AmountInput = Union[int, str, Decimal]


class LedgerError(ValueError):
    """Raised for invalid amounts or invalid state transitions."""


class InsufficientBudgetError(LedgerError):
    """Raised when an operation would commit more than the workflow cap."""


def quantize_cents(value: AmountInput) -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded to whole cents.

    Accepts ``int``, ``str`` and ``Decimal``. Refuses ``bool``, ``float``,
    non-finite values, unparsable strings and negative amounts.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"amount must be int, str or Decimal, not {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, (int, str)):
        try:
            amount = Decimal(value)
        except InvalidOperation as exc:
            raise LedgerError(f"invalid amount: {value!r}") from exc
    else:
        raise LedgerError(f"amount must be int, str or Decimal, not {type(value).__name__}")
    if not amount.is_finite():
        raise LedgerError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"amount must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _cents_str(value: Decimal) -> str:
    return str(value.quantize(CENT, rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class Snapshot:
    """Deterministic balance snapshot; all values are cent-quantized."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> Dict[str, str]:
        return {
            "cap": _cents_str(self.cap),
            "reserved": _cents_str(self.reserved),
            "settled": _cents_str(self.settled),
            "available": _cents_str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ordered audit log record."""

    seq: int
    event: str
    step_id: str
    amount: Decimal
    detail: Optional[Decimal] = None

    def as_dict(self) -> Dict[str, object]:
        data: Dict[str, object] = {
            "seq": self.seq,
            "event": self.event,
            "step_id": self.step_id,
            "amount": _cents_str(self.amount),
        }
        if self.detail is not None:
            data["detail"] = _cents_str(self.detail)
        return data


@dataclass(frozen=True)
class Reconciliation:
    """Totals behind the identity ``holds + excess = settled + released + reserved``."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    reserved: Decimal

    @property
    def difference(self) -> Decimal:
        return (self.holds + self.excess) - (self.settled + self.released + self.reserved)

    @property
    def balanced(self) -> bool:
        return self.difference == 0


@dataclass
class _Step:
    hold: Decimal
    status: str  # "reserved", "settled" or "released"
    charged: Decimal = Decimal("0.00")
    excess: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")


class CostLedger:
    """Budget ledger for one multi-step workflow."""

    def __init__(self, workflow_id: str, workflow_cap_usd: AmountInput) -> None:
        if not isinstance(workflow_id, str) or not workflow_id:
            raise LedgerError("workflow_id must be a non-empty string")
        self.workflow_id = workflow_id
        self.workflow_cap_usd = quantize_cents(workflow_cap_usd)
        self._steps: Dict[str, _Step] = {}
        self._log: List[AuditEntry] = []
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._holds_total = Decimal("0.00")
        self._excess_total = Decimal("0.00")
        self._released_total = Decimal("0.00")

    # ----- helpers -------------------------------------------------------

    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")

    def _available(self) -> Decimal:
        return self.workflow_cap_usd - self._reserved - self._settled

    def _record(self, event: str, step_id: str, amount: Decimal, detail: Optional[Decimal] = None) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, event, step_id, amount, detail))

    def _open_step(self, step_id: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"step {step_id!r} has no reservation")
        if step.status != "reserved":
            raise LedgerError(f"step {step_id!r} is already {step.status}")
        return step

    # ----- operations ----------------------------------------------------

    def reserve(self, step_id: str, amount: AmountInput) -> None:
        """Place a hold for ``step_id``. Refused if it would exceed the cap."""
        self._check_step_id(step_id)
        hold = quantize_cents(amount)
        if step_id in self._steps:
            raise LedgerError(f"duplicate reservation for step {step_id!r}")
        if hold > self._available():
            raise InsufficientBudgetError(
                f"hold {_cents_str(hold)} for step {step_id!r} exceeds available "
                f"{_cents_str(self._available())}"
            )
        self._steps[step_id] = _Step(hold=hold, status="reserved")
        self._reserved += hold
        self._holds_total += hold
        self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: AmountInput) -> None:
        """Charge the actual cost of an open step and release any remainder.

        A charge above the hold is accepted only when the free budget covers
        the excess; otherwise it is refused and the step stays open.
        """
        self._check_step_id(step_id)
        charge = quantize_cents(actual)
        step = self._open_step(step_id)
        if charge > step.hold:
            excess = charge - step.hold
            if excess > self._available():
                raise InsufficientBudgetError(
                    f"charge {_cents_str(charge)} for step {step_id!r} exceeds hold "
                    f"{_cents_str(step.hold)} by {_cents_str(excess)}, which is more than "
                    f"available {_cents_str(self._available())}"
                )
            remainder = Decimal("0.00")
            step.excess = excess
            self._excess_total += excess
        else:
            excess = Decimal("0.00")
            remainder = step.hold - charge
            step.released = remainder
            self._released_total += remainder
        self._reserved -= step.hold
        self._settled += charge
        step.charged = charge
        step.status = "settled"
        self._record("settle", step_id, charge, remainder if charge <= step.hold else excess)
        if remainder > 0:
            self._record("refund", step_id, remainder)

    def release(self, step_id: str) -> None:
        """Return the whole hold of an open step without charging it."""
        self._check_step_id(step_id)
        step = self._open_step(step_id)
        step.released = step.hold
        step.status = "released"
        self._reserved -= step.hold
        self._released_total += step.hold
        self._record("release", step_id, step.hold)

    # ----- reporting -----------------------------------------------------

    def snapshot(self) -> Snapshot:
        return Snapshot(
            cap=self.workflow_cap_usd,
            reserved=self._reserved,
            settled=self._settled,
            available=self._available(),
        )

    def audit_log(self) -> List[AuditEntry]:
        return list(self._log)

    def step_status(self, step_id: str) -> Optional[str]:
        step = self._steps.get(step_id)
        return None if step is None else step.status

    def reconcile(self) -> Reconciliation:
        """Return the totals behind the reconciliation identity."""
        return Reconciliation(
            holds=self._holds_total,
            excess=self._excess_total,
            settled=self._settled,
            released=self._released_total,
            reserved=self._reserved,
        )
