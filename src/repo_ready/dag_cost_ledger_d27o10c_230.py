"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap. Each step reserves (holds) an amount before it
runs, then is settled with its actual charge, or released without a charge.

Rules
-----
* All money is :class:`decimal.Decimal`. ``float`` is rejected. ``int``,
  ``str`` and ``Decimal`` inputs are converted exactly.
* The sign of every amount is checked on the value as given, before any
  rounding, so ``-0.004`` is refused rather than becoming ``-0.00``.
  Non-negative amounts are then rounded half-up to cents.
* A reservation is refused when it exceeds the available balance.
* Settling below the hold refunds the remainder (released). Settling above
  the hold is accepted only when the free budget covers the excess; the
  excess is then counted in ``excess``. Otherwise it is refused.
* Reconciliation invariant::

      holds + excess == settled + released + reserved

  where ``holds`` is the sum of all reservations ever made, ``reserved`` is
  the sum of holds still open, and ``excess`` is the total charge above hold.
* ``available = cap - settled - reserved``.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, Optional, Tuple

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "DagCostLedger",
    "InvalidTransitionError",
    "LedgerError",
    "ReconciliationError",
]

_CENTS = Decimal("0.01")

_OPEN = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class BudgetExceededError(LedgerError):
    """An amount would take committed spend past the workflow cap."""


class InvalidTransitionError(LedgerError):
    """A step operation is not allowed in the step's current state."""


class ReconciliationError(LedgerError):
    """The ledger totals do not satisfy the reconciliation invariant."""


@dataclass(frozen=True)
class BalanceSnapshot:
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
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    refund: Decimal = Decimal("0.00")
    excess: Decimal = Decimal("0.00")


@dataclass
class _Step:
    hold: Decimal
    state: str = _OPEN
    charged: Optional[Decimal] = None


def _to_cents(name: str, value: object) -> Decimal:
    """Validate sign on the raw value, then round half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(
            f"{name} must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        raw = Decimal(value)
    except (InvalidOperation, ValueError):
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not raw.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if raw < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    try:
        return raw.quantize(_CENTS, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise ValueError(f"{name} is too large: {value!r}") from None


def _validate_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise ValueError(f"step_id must be a non-empty string, got {step_id!r}")
    return step_id


class DagCostLedger:
    """Tracks a workflow budget with per-step holds, settlements and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: Dict[str, _Step] = {}
        self._holds_total = Decimal("0.00")
        self._settled_total = Decimal("0.00")
        self._released_total = Decimal("0.00")
        self._excess_total = Decimal("0.00")
        self._reserved_total = Decimal("0.00")
        self._log: list[AuditEntry] = []

    # -- queries -------------------------------------------------------
    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> Optional[str]:
        step = self._steps.get(step_id)
        return None if step is None else step.state

    def snapshot(self) -> BalanceSnapshot:
        available = self._cap - self._settled_total - self._reserved_total
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved_total,
            settled=self._settled_total,
            available=available,
        )

    def reconcile(self) -> Dict[str, str]:
        """Check holds + excess == settled + released + reserved."""
        left = self._holds_total + self._excess_total
        right = self._settled_total + self._released_total + self._reserved_total
        if left != right:
            raise ReconciliationError(
                f"ledger mismatch: holds+excess={left} != settled+released+reserved={right}"
            )
        return {
            "holds": str(self._holds_total),
            "excess": str(self._excess_total),
            "settled": str(self._settled_total),
            "released": str(self._released_total),
            "reserved": str(self._reserved_total),
        }

    # -- transitions ---------------------------------------------------
    def reserve(self, step_id: str, amount: object) -> None:
        step_id = _validate_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise BudgetExceededError(
                f"reservation {hold} for {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._holds_total += hold
        self._reserved_total += hold
        self._append("reserve", step_id, hold)

    def settle(self, step_id: str, charged: object) -> None:
        """Settle a reserved step with its actual charge."""
        step_id = _validate_step_id(step_id)
        charge = _to_cents("charged", charged)
        step = self._require_open(step_id, "settle")
        # Free budget once this step's hold is converted into the charge.
        free_after_hold = self.snapshot().available + step.hold
        if charge > free_after_hold:
            raise BudgetExceededError(
                f"charge {charge} for {step_id!r} exceeds hold {step.hold} "
                f"and free budget {free_after_hold - step.hold}"
            )
        excess = Decimal("0.00")
        refund = Decimal("0.00")
        if charge > step.hold:
            excess = charge - step.hold
            self._excess_total += excess
        else:
            refund = step.hold - charge
            self._released_total += refund
        self._reserved_total -= step.hold
        self._settled_total += charge
        step.state = _SETTLED
        step.charged = charge
        self._append("settle", step_id, charge, refund=refund, excess=excess)

    def release(self, step_id: str) -> None:
        """Cancel a reserved step, releasing its whole hold without a charge."""
        step_id = _validate_step_id(step_id)
        step = self._require_open(step_id, "release")
        self._released_total += step.hold
        self._reserved_total -= step.hold
        step.state = _RELEASED
        self._append("release", step_id, step.hold, refund=step.hold)

    # -- helpers -------------------------------------------------------
    def _require_open(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != _OPEN:
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: already {step.state}"
            )
        return step

    def _append(
        self,
        action: str,
        step_id: str,
        amount: Decimal,
        refund: Decimal = Decimal("0.00"),
        excess: Decimal = Decimal("0.00"),
    ) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                refund=refund,
                excess=excess,
            )
        )
