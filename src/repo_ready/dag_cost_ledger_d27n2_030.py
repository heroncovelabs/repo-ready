"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap.  Each step reserves ("holds") an amount before it
runs, then is settled with its actual charge or released without a charge.

Rules
-----
* All money is :class:`decimal.Decimal`, rounded half-up to cents.  Floats and
  booleans are rejected.  Signs are checked on the value as given, *before*
  rounding, so ``-0.004`` is refused rather than rounded to ``-0.00``.
* ``reserved`` is the sum of open holds; ``settled`` is the sum of all settled
  charges (including any excess); ``available = cap - reserved - settled``.
  Invariant: ``reserved + settled <= cap``.
* ``reserve`` refuses a hold larger than ``available``.
* ``settle`` with ``charge <= hold`` refunds the remainder (``hold - charge``).
* ``settle`` with ``charge > hold`` accepts the overage only if the free budget
  covers it (``charge - hold <= available``); otherwise it is refused.  The
  overage is recorded as ``excess`` so reconciliation still balances.
* ``release`` drops an open hold without any charge.
* Each step can be reserved once.  Settling or releasing a step that is not
  currently held is refused.

Reconciliation identity::

    holds + excess == settled + released + still_on_hold

Only the Python standard library is used; output is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "DuplicateStepError",
    "InvalidTransitionError",
    "LedgerError",
    "Reconciliation",
    "UnknownStepError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

_OPEN = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class BudgetExceededError(LedgerError):
    """A hold or an overage would push the workflow past its cap."""


class DuplicateStepError(LedgerError):
    """A step id was reserved more than once."""


class UnknownStepError(LedgerError):
    """A step id that has never been reserved was referenced."""


class InvalidTransitionError(LedgerError):
    """A step was settled or released from a state that does not allow it."""


def _money(name: str, value: object) -> Decimal:
    """Parse ``value`` to a non-negative, cent-rounded Decimal.

    The sign is checked on the raw value before rounding, so a small negative
    amount such as ``-0.004`` is rejected instead of becoming ``-0.00``.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    cents = number.quantize(_CENTS, rounding=ROUND_HALF_UP)
    if cents == 0:
        # Normalise negative zero (e.g. "-0.000") to a plain 0.00.
        return _ZERO
    return cents


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all in cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ledger event, numbered in the order it happened."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    refunded: Decimal = _ZERO
    excess: Decimal = _ZERO

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "refunded": str(self.refunded),
            "excess": str(self.excess),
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


@dataclass
class _Step:
    hold: Decimal
    status: str = _OPEN
    charge: Decimal = _ZERO
    refunded: Decimal = _ZERO
    excess: Decimal = _ZERO


class WorkflowCostLedger:
    """Budget ledger for one workflow.  See the module docstring for the rules."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _money("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._order: list[str] = []
        self._log: list[AuditEntry] = []
        self._reserved = _ZERO
        self._settled = _ZERO

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _check_step_id(step_id: object) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError("step_id must be a non-empty string")
        return step_id

    def _available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def _record(self, action: str, step_id: str, amount: Decimal,
                refunded: Decimal = _ZERO, excess: Decimal = _ZERO) -> None:
        self._log.append(AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            refunded=refunded,
            excess=excess,
        ))

    def _open_step(self, step_id: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise UnknownStepError(f"step {step_id!r} has never been reserved")
        if step.status != _OPEN:
            raise InvalidTransitionError(f"step {step_id!r} is already {step.status}")
        return step

    # -- transitions -------------------------------------------------------

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        """Hold ``amount`` for ``step_id`` before the step runs."""
        step_id = self._check_step_id(step_id)
        hold = _money("amount", amount)
        if step_id in self._steps:
            raise DuplicateStepError(f"step {step_id!r} already has a reservation")
        if hold > self._available():
            raise BudgetExceededError(
                f"hold {hold} for step {step_id!r} exceeds available {self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._order.append(step_id)
        self._reserved += hold
        self._record("reserve", step_id, hold)
        return self.snapshot()

    def settle(self, step_id: str, charge: Decimal | int | str) -> BalanceSnapshot:
        """Settle a held step with its actual ``charge``.

        A charge below the hold refunds the remainder.  A charge above the
        hold is accepted only when the free budget covers the overage.
        """
        step_id = self._check_step_id(step_id)
        actual = _money("charge", charge)
        step = self._open_step(step_id)
        overage = actual - step.hold
        if overage > 0 and overage > self._available():
            raise BudgetExceededError(
                f"charge {actual} for step {step_id!r} exceeds hold {step.hold} "
                f"by {overage}, which is more than available {self._available()}"
            )
        refund = step.hold - actual if overage < 0 else _ZERO
        excess = overage if overage > 0 else _ZERO
        step.status = _SETTLED
        step.charge = actual
        step.refunded = refund
        step.excess = excess
        self._reserved -= step.hold
        self._settled += actual
        self._record("settle", step_id, actual, refunded=refund, excess=excess)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Drop the open hold for ``step_id`` without any charge."""
        step_id = self._check_step_id(step_id)
        step = self._open_step(step_id)
        step.status = _RELEASED
        step.refunded = step.hold
        self._reserved -= step.hold
        self._record("release", step_id, _ZERO, refunded=step.hold)
        return self.snapshot()

    # -- views -------------------------------------------------------------

    def snapshot(self) -> BalanceSnapshot:
        """Current balances: cap, reserved, settled and available."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._available(),
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Audit entries in the order they were recorded."""
        return tuple(self._log)

    def reconcile(self) -> Reconciliation:
        """Check that holds + excess equal settled + released + still on hold."""
        holds = _ZERO
        excess = _ZERO
        settled = _ZERO
        released = _ZERO
        on_hold = _ZERO
        for step_id in self._order:
            step = self._steps[step_id]
            holds += step.hold
            excess += step.excess
            if step.status == _SETTLED:
                settled += step.charge
                released += step.refunded
            elif step.status == _RELEASED:
                released += step.refunded
            else:
                on_hold += step.hold
        return Reconciliation(
            holds=holds,
            excess=excess,
            settled=settled,
            released=released,
            on_hold=on_hold,
        )
