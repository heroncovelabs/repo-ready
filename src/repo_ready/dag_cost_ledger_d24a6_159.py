"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget:

* ``workflow_cap_usd`` - the total budget for the workflow.
* per-step reservation holds - money set aside before a step runs.
* settled charges - the actual cost of a step once it finishes.
* released remainders - the part of a hold that was not spent (a partial
  refund on settlement, or a full release when a step is cancelled).

Model
-----
::

    reserved  = sum of open holds
    settled   = sum of settled charges
    available = cap - reserved - settled

Every amount is a :class:`decimal.Decimal`; floats and other types are
rejected so results are exact.  Amounts are rounded half-up to cents on
entry.  Negative amounts, duplicate reservations, settling an unreserved or
already settled step, and any commitment past the cap are refused.  Each
accepted operation appends an entry to an ordered audit log.  Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Dict, List, Optional

__all__ = [
    "CENT",
    "AuditEntry",
    "InvalidTransitionError",
    "OverBudgetError",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class InvalidTransitionError(ValueError):
    """Raised for duplicate reservations and settling or releasing a step in the wrong state."""


class OverBudgetError(ValueError):
    """Raised when a reservation or charge would push commitments past the cap."""


def to_cents(value: object, name: str = "amount") -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents.

    Raises ``TypeError`` for non-Decimal input (including ``float`` and ``int``)
    and ``ValueError`` for non-finite or negative values.
    """
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal, got {type(value).__name__}")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise ValueError(f"{name} must not be negative")
    try:
        return value.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:  # pragma: no cover - quantize overflow
        raise ValueError(f"{name} is out of range") from exc


@dataclass(frozen=True)
class AuditEntry:
    """One ordered audit log record."""

    seq: int
    action: str
    step_id: Optional[str]
    amount: Decimal
    balance_available: Decimal


class WorkflowCostLedger:
    """Budget ledger for one workflow with per-step reservation holds."""

    def __init__(self, workflow_id: str, workflow_cap_usd: Decimal) -> None:
        if not isinstance(workflow_id, str) or not workflow_id:
            raise ValueError("workflow_id must be a non-empty string")
        self.workflow_id = workflow_id
        self.workflow_cap_usd = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: Dict[str, Decimal] = {}
        self._settled: Dict[str, Decimal] = {}
        self._released_total = _ZERO
        self._log: List[AuditEntry] = []

    # ----- derived balances -------------------------------------------------

    @property
    def reserved(self) -> Decimal:
        """Sum of currently open reservation holds."""
        return sum(self._holds.values(), _ZERO)

    @property
    def settled(self) -> Decimal:
        """Sum of settled charges."""
        return sum(self._settled.values(), _ZERO)

    @property
    def released(self) -> Decimal:
        """Total money returned to the budget from holds (refunds and releases)."""
        return self._released_total

    @property
    def available(self) -> Decimal:
        """Budget not yet reserved or settled."""
        return self.workflow_cap_usd - self.reserved - self.settled

    def snapshot(self) -> Dict[str, str]:
        """Return a deterministic balance snapshot with cent-formatted strings."""
        return {
            "workflow_id": self.workflow_id,
            "cap": str(self.workflow_cap_usd),
            "reserved": str(self.reserved.quantize(CENT)),
            "settled": str(self.settled.quantize(CENT)),
            "released": str(self.released.quantize(CENT)),
            "available": str(self.available.quantize(CENT)),
        }

    @property
    def audit_log(self) -> List[AuditEntry]:
        """Ordered audit entries for every accepted operation."""
        return list(self._log)

    # ----- transitions -------------------------------------------------------

    def reserve(self, step_id: str, amount: Decimal) -> Decimal:
        """Place a hold of ``amount`` for ``step_id`` and return the held amount."""
        self._check_step_id(step_id)
        held = to_cents(amount, "amount")
        if step_id in self._holds or step_id in self._settled:
            raise InvalidTransitionError(f"step {step_id!r} already reserved")
        if held > self.available:
            raise OverBudgetError(
                f"reserving {held} for step {step_id!r} exceeds available {self.available}"
            )
        self._holds[step_id] = held
        self._record("reserve", step_id, held)
        return held

    def settle(self, step_id: str, actual: Decimal) -> Decimal:
        """Settle ``step_id`` at ``actual`` cost and release the unused remainder.

        Returns the amount released back to the budget (``hold - actual``).
        """
        self._check_step_id(step_id)
        if step_id not in self._holds:
            if step_id in self._settled:
                raise InvalidTransitionError(f"step {step_id!r} already settled")
            raise InvalidTransitionError(f"step {step_id!r} is not reserved")
        charge = to_cents(actual, "actual")
        hold = self._holds[step_id]
        if charge > hold:
            raise OverBudgetError(
                f"actual {charge} for step {step_id!r} exceeds its hold {hold}"
            )
        refund = hold - charge
        del self._holds[step_id]
        self._settled[step_id] = charge
        self._released_total += refund
        self._record("settle", step_id, charge)
        if refund:
            self._record("release", step_id, refund)
        return refund

    def release(self, step_id: str) -> Decimal:
        """Cancel the hold for ``step_id`` and return the full released amount."""
        self._check_step_id(step_id)
        if step_id not in self._holds:
            raise InvalidTransitionError(f"step {step_id!r} is not reserved")
        held = self._holds.pop(step_id)
        self._released_total += held
        self._record("release", step_id, held)
        return held

    # ----- helpers -----------------------------------------------------------

    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise ValueError("step_id must be a non-empty string")

    def _record(self, action: str, step_id: Optional[str], amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance_available=self.available,
            )
        )
