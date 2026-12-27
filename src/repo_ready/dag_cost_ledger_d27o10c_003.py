"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget.  Each step reserves a
hold against the cap, then either settles (charges an actual amount) or is
released (its hold is cancelled without charge).

Rules
-----
* All amounts are :class:`decimal.Decimal`.  ``int`` and ``str`` inputs are
  converted exactly; ``float``, ``bool``, non-finite values and anything else
  are rejected.
* The sign of every amount is checked on the value as given, *before* any
  rounding, so ``-0.004`` is refused rather than becoming ``-0.00``.
* After the sign check, amounts are rounded half-up to cents.
* ``reserved + settled`` may never exceed ``cap``.  A hold is refused when it
  does not fit in the available budget.
* A settlement at or below its hold releases the remainder.  A settlement
  above its hold (an *excess*) is accepted only if the excess fits in the
  currently available budget; otherwise it is refused and nothing changes.
* Reconciliation is exact::

      holds + excess == settled + released + reserved

  where ``holds`` is the sum of every hold ever placed, ``excess`` the sum of
  settlement amounts above their holds, ``settled`` the sum of all settled
  charges, ``released`` the sum of released remainders (including full
  releases), and ``reserved`` the sum of holds still open.

Invalid transitions (duplicate step ids, settling or releasing a step that is
not open, unknown steps) raise :class:`InvalidTransitionError`.  Refusals
never change the ledger and are not written to the audit log.  Only successful
transitions are logged, in order, with sequence numbers starting at 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationResult",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_OPEN = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(Exception):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError, ValueError):
    """An amount or cap is not a finite, non-negative Decimal-compatible value."""


class OverBudgetError(LedgerError):
    """An operation would push reserved plus settled past the workflow cap."""


class InvalidTransitionError(LedgerError):
    """A step transition is not allowed in the step's current state."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all rounded to cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal
    released: Decimal
    excess: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    available_after: Decimal


@dataclass(frozen=True)
class ReconciliationResult:
    """Exact accounting identity check; ``balanced`` is True when it holds."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    reserved: Decimal
    difference: Decimal

    @property
    def balanced(self) -> bool:
        return self.difference == Decimal("0.00")


@dataclass
class _Step:
    hold: Decimal
    status: str
    charge: Decimal = Decimal("0.00")


def _to_cents(name: str, value: object) -> Decimal:
    """Convert ``value`` to a non-negative cent-rounded Decimal.

    The sign is checked on the exact value before rounding.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(
            f"{name} must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        raise InvalidAmountError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise InvalidAmountError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise InvalidAmountError(f"{name} must not be negative, got {value!r}")
    try:
        return number.quantize(_CENTS, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise InvalidAmountError(f"{name} is too large: {value!r}") from None


class WorkflowCostLedger:
    """Budget ledger for one multi-step workflow.

    Example::

        ledger = WorkflowCostLedger("12.50")
        ledger.reserve("plan", "5.00")
        ledger.settle("plan", "4.99")      # releases 0.01
        ledger.snapshot().available         # Decimal('7.51')
    """

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._holds = Decimal("0.00")
        self._excess = Decimal("0.00")
        self._released = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._reserved = Decimal("0.00")
        self._log: list[AuditEntry] = []

    # ------------------------------------------------------------------ helpers
    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def _available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    @staticmethod
    def _check_step_id(step_id: object) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise InvalidTransitionError("step_id must be a non-empty string")
        return step_id

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                available_after=self._available(),
            )
        )

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unknown step {step_id!r}")
        if step.status != _OPEN:
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: it is {step.status}"
            )
        return step

    # -------------------------------------------------------------- transitions
    def reserve(self, step_id: str, hold_usd: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refused if it does not fit the budget."""
        step_id = self._check_step_id(step_id)
        hold = _to_cents("hold_usd", hold_usd)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        if hold > self._available():
            raise OverBudgetError(
                f"hold {hold} for step {step_id!r} exceeds available {self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold, status=_OPEN)
        self._holds += hold
        self._reserved += hold
        self._record("reserve", step_id, hold)
        return self.snapshot()

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge the actual amount for an open step and release any remainder.

        A charge above the hold is accepted only when the excess fits in the
        available budget; otherwise :class:`OverBudgetError` is raised.
        """
        step_id = self._check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        step = self._open_step(step_id, "settle")
        excess = actual - step.hold
        if excess > 0 and excess > self._available():
            raise OverBudgetError(
                f"charge {actual} for step {step_id!r} exceeds hold {step.hold} "
                f"by {excess}, more than available {self._available()}"
            )
        released = step.hold - actual if excess < 0 else Decimal("0.00")
        self._reserved -= step.hold
        self._settled += actual
        self._released += released
        if excess > 0:
            self._excess += excess
        step.status = _SETTLED
        step.charge = actual
        self._record("settle", step_id, actual)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel an open step's hold entirely, with no charge."""
        step_id = self._check_step_id(step_id)
        step = self._open_step(step_id, "release")
        self._reserved -= step.hold
        self._released += step.hold
        step.status = _RELEASED
        self._record("release", step_id, step.hold)
        return self.snapshot()

    # ---------------------------------------------------------------- reporting
    def snapshot(self) -> BalanceSnapshot:
        """Current balances. ``available`` is cap - reserved - settled."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._available(),
            released=self._released,
            excess=self._excess,
        )

    def reconcile(self) -> ReconciliationResult:
        """Check holds + excess == settled + released + reserved exactly."""
        left = self._holds + self._excess
        right = self._settled + self._released + self._reserved
        return ReconciliationResult(
            holds=self._holds,
            excess=self._excess,
            settled=self._settled,
            released=self._released,
            reserved=self._reserved,
            difference=left - right,
        )
