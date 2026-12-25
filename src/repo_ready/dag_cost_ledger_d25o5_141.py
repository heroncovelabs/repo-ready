"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Pure standard library.  :class:`WorkflowCostLedger` is created with a
``workflow_cap_usd`` budget.  Each step of the workflow first places a
reservation hold (:meth:`WorkflowCostLedger.reserve`) for the amount it may
spend; when the step finishes it is settled (:meth:`WorkflowCostLedger.settle`)
with the actual charge.  The difference between the hold and the actual charge
is released back to the budget as a partial refund.

Rules:

- All money is :class:`~decimal.Decimal`; floats are rejected so no binary
  rounding error can enter the ledger.  Amounts are rounded to whole cents
  with ``ROUND_HALF_UP`` when they are recorded.
- ``reserved + settled`` may never exceed ``workflow_cap_usd``; a reservation
  that would cross the cap raises :class:`OverBudgetError` and changes nothing.
- A step can be reserved only once, and only settled once, after it was
  reserved.  Settling an unknown or unreserved step is refused, as is settling
  for more than was reserved.
- :meth:`WorkflowCostLedger.snapshot` returns cap, reserved, settled and
  available amounts; ``available = cap - reserved - settled``.
- Every accepted action appends one :class:`AuditEntry` with a sequence number,
  so the audit log is ordered and deterministic.
- :meth:`WorkflowCostLedger.reconcile` recomputes all totals from the per-step
  records and raises :class:`ReconciliationError` if they disagree with the
  running totals.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CENT",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationError",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class OverBudgetError(LedgerError):
    """A reservation would take reserved plus settled past the cap."""


class ReconciliationError(LedgerError):
    """Recomputed totals disagree with the ledger's running totals."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances in USD, all quantized to cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger action; ``seq`` starts at 1 and increases by 1."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal


@dataclass
class _Step:
    reserved: Decimal
    settled: Decimal | None = None
    released: Decimal = ZERO


def _to_cents(value: object, field: str) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded to whole cents."""
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, int):
        amount = Decimal(value)
    elif isinstance(value, str):
        try:
            amount = Decimal(value.strip())
        except InvalidOperation:
            raise LedgerError(f"{field} is not a decimal number: {value!r}") from None
    else:
        raise LedgerError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    if not amount.is_finite():
        raise LedgerError(f"{field} must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"{field} must not be negative: {value!r}")
    return amount.quantize(CENT, rounding="ROUND_HALF_UP")


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError(f"step_id must be a non-empty string, got {step_id!r}")
    return step_id.strip()


class WorkflowCostLedger:
    """Budget ledger for one workflow; see the module docstring for the rules."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._reserved = ZERO
        self._settled = ZERO
        self._audit: list[AuditEntry] = []

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
            )
        )

    def reserve(self, step_id: object, amount: object) -> None:
        """Place a hold of ``amount`` USD for a new step."""
        sid = _check_step_id(step_id)
        hold = _to_cents(amount, "amount")
        if sid in self._steps:
            raise LedgerError(f"step {sid!r} is already reserved")
        if self._reserved + self._settled + hold > self._cap:
            raise OverBudgetError(
                f"reserving {hold} for {sid!r} exceeds cap {self._cap} "
                f"(reserved {self._reserved}, settled {self._settled})"
            )
        self._steps[sid] = _Step(reserved=hold)
        self._reserved += hold
        self._record("reserve", sid, hold, ZERO)

    def settle(self, step_id: object, actual: object) -> Decimal:
        """Settle a reserved step with its ``actual`` charge.

        The part of the hold not charged is released back to the budget.
        Returns the released amount.
        """
        sid = _check_step_id(step_id)
        charge = _to_cents(actual, "actual")
        step = self._steps.get(sid)
        if step is None:
            raise LedgerError(f"cannot settle unknown step {sid!r}")
        if step.settled is not None:
            raise LedgerError(f"step {sid!r} is already settled")
        if charge > step.reserved:
            raise LedgerError(
                f"actual {charge} for {sid!r} exceeds its reservation {step.reserved}"
            )
        released = step.reserved - charge
        step.settled = charge
        step.released = released
        self._reserved -= step.reserved
        self._settled += charge
        self._record("settle", sid, charge, released)
        return released

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all accepted actions in the order they happened."""
        return tuple(self._audit)

    def reconcile(self) -> BalanceSnapshot:
        """Recompute totals from per-step records and check them.

        Returns the snapshot when the running totals match the per-step
        records, otherwise raises :class:`ReconciliationError`.
        """
        reserved = ZERO
        settled = ZERO
        for sid, step in self._steps.items():
            if step.settled is None:
                reserved += step.reserved
            else:
                settled += step.settled
                if step.settled + step.released != step.reserved:
                    raise ReconciliationError(f"step {sid!r} does not balance")
        if reserved != self._reserved or settled != self._settled:
            raise ReconciliationError(
                f"running totals (reserved {self._reserved}, settled {self._settled}) "
                f"differ from records (reserved {reserved}, settled {settled})"
            )
        return self.snapshot()
