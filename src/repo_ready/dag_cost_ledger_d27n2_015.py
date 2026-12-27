"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget:

* ``workflow_cap_usd`` - the total budget for the workflow.
* per-step **holds** - ``reserve(step_id, amount)`` sets money aside before a
  step runs.  Holds may never push ``reserved + settled`` past the cap.
* **settlement** - ``settle(step_id, charged)`` records the actual charge for a
  reserved step.  The charge must be non-negative and must not exceed the hold;
  the unused remainder of the hold is released back to the available budget.
* **release** - ``release(step_id)`` cancels an open hold in full.

Rules
-----
* Every amount is a :class:`decimal.Decimal` (or ``int``); floats are rejected.
  The sign is checked on the value as given, *before* any rounding, so a value
  such as ``-0.004`` is refused rather than rounded to ``-0.00``.
* Accepted amounts are rounded half-up to whole cents.
* A charge above its hold is refused (it is never accepted, so no excess is
  ever recorded).  Consequently ``reserved + settled <= cap`` always holds.
* A step id can be reserved only once.  Only a reserved (open) step can be
  settled or released, and only once.

Reconciliation
--------------
For every hold ever placed::

    total_holds = settled + released + still_open

:meth:`WorkflowCostLedger.reconcile` recomputes each side from the per-step
records and checks it against the running totals.  It raises
:class:`LedgerError` if they disagree.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Tuple, Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "ReconciliationReport",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

_OPEN = "open"
_SETTLED = "settled"
_RELEASED = "released"

AmountInput = Union[Decimal, int]


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget holds and invalid transitions."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balance figures at one point in time, all rounded to cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ordered audit log record.

    ``action`` is one of ``"init"``, ``"reserve"``, ``"settle"`` or ``"release"``.
    ``amount`` is the hold for ``reserve``, the charge for ``settle`` and the
    released amount for ``release``; it is ``None`` for ``init``.
    """

    seq: int
    action: str
    step_id: str | None
    amount: Decimal | None


@dataclass(frozen=True)
class ReconciliationReport:
    """Totals used to check ``total_holds == settled + released + still_open``."""

    total_holds: Decimal
    settled: Decimal
    released: Decimal
    still_open: Decimal

    @property
    def balanced(self) -> bool:
        return self.total_holds == self.settled + self.released + self.still_open


@dataclass
class _StepRecord:
    hold: Decimal
    state: str = _OPEN
    charged: Decimal = ZERO


def _to_cents(value: AmountInput, name: str) -> Decimal:
    """Validate the sign on the raw value, then round half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise TypeError(f"{name} must be a Decimal or int, not {type(value).__name__}")
    amount = Decimal(value)
    if not amount.is_finite():
        raise LedgerError(f"{name} must be finite")
    if amount < 0:  # sign of the raw value, before rounding
        raise LedgerError(f"{name} must not be negative")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise LedgerError(f"{name} is too large") from exc


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str):
        raise TypeError("step_id must be a str")
    if not step_id:
        raise LedgerError("step_id must not be empty")
    return step_id


class WorkflowCostLedger:
    """Budget ledger for one workflow with per-step holds and settlements."""

    def __init__(self, workflow_cap_usd: AmountInput) -> None:
        cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._cap: Decimal = cap
        self._reserved: Decimal = ZERO  # sum of open holds
        self._settled: Decimal = ZERO  # sum of settled charges
        self._released: Decimal = ZERO  # sum of released remainders
        self._steps: Dict[str, _StepRecord] = {}
        self._log: List[AuditEntry] = []
        self._append("init", None, None)

    # ------------------------------------------------------------------ helpers
    def _append(self, action: str, step_id: str | None, amount: Decimal | None) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    def _available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    # ------------------------------------------------------------- operations
    def reserve(self, step_id: str, amount: AmountInput) -> Decimal:
        """Place a hold for ``step_id``. Returns the rounded hold amount."""
        step_id = _check_step_id(step_id)
        hold = _to_cents(amount, "amount")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self._available():
            raise LedgerError(
                f"hold {hold} for step {step_id!r} exceeds available budget {self._available()}"
            )
        self._steps[step_id] = _StepRecord(hold=hold)
        self._reserved += hold
        self._append("reserve", step_id, hold)
        return hold

    def settle(self, step_id: str, charged: AmountInput) -> Decimal:
        """Record the actual charge for an open step.

        The charge must not exceed the hold.  The remainder of the hold is
        released.  Returns the amount released.
        """
        step_id = _check_step_id(step_id)
        charge = _to_cents(charged, "charged")
        record = self._open_record(step_id, "settle")
        if charge > record.hold:
            raise LedgerError(
                f"charge {charge} for step {step_id!r} exceeds its hold {record.hold}"
            )
        remainder = record.hold - charge
        record.state = _SETTLED
        record.charged = charge
        self._reserved -= record.hold
        self._settled += charge
        self._released += remainder
        self._append("settle", step_id, charge)
        if remainder:
            self._append("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel an open hold in full. Returns the released amount."""
        step_id = _check_step_id(step_id)
        record = self._open_record(step_id, "release")
        record.state = _RELEASED
        self._reserved -= record.hold
        self._released += record.hold
        self._append("release", step_id, record.hold)
        return record.hold

    def _open_record(self, step_id: str, action: str) -> _StepRecord:
        record = self._steps.get(step_id)
        if record is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if record.state != _OPEN:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {record.state}")
        return record

    # ---------------------------------------------------------------- queries
    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._available(),
        )

    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reconcile(self) -> ReconciliationReport:
        """Check total holds against settled, released and still-open amounts.

        Raises :class:`LedgerError` if the per-step records disagree with the
        running totals.
        """
        total_holds = ZERO
        settled = ZERO
        released = ZERO
        still_open = ZERO
        for record in self._steps.values():
            total_holds += record.hold
            if record.state == _SETTLED:
                settled += record.charged
                released += record.hold - record.charged
            elif record.state == _RELEASED:
                released += record.hold
            else:
                still_open += record.hold
        report = ReconciliationReport(total_holds, settled, released, still_open)
        if (
            not report.balanced
            or settled != self._settled
            or released != self._released
            or still_open != self._reserved
        ):
            raise LedgerError("ledger does not reconcile")
        return report
