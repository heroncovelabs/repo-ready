"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap. Each step reserves a hold before it spends.
When the step settles, its actual charge replaces the hold: a charge below
the hold releases the remainder back to the workflow, and a charge above the
hold is accepted only when the free budget covers the excess.

Invariants
----------
* ``reserved + settled <= cap`` after every successful operation.
* Each step is reserved at most once and then closes exactly once, either by
  :meth:`WorkflowCostLedger.settle` or :meth:`WorkflowCostLedger.release`.

Reconciliation
--------------
Over the life of the ledger::

    holds + excess = settled + released + still_on_hold

where ``holds`` is the sum of every reservation, ``excess`` is the sum of
charges above their hold, ``settled`` is the sum of all charges, ``released``
is the sum of refunds (released holds plus partial refunds), and
``still_on_hold`` is the sum of open holds.

Money is :class:`decimal.Decimal` only. Floats and booleans are rejected.
Amounts are rounded half-up to cents on entry. Negative amounts are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "OverBudgetError",
    "InvalidTransitionError",
    "Reconciliation",
    "WorkflowCostLedger",
]

_CENT = Decimal("0.01")
_ZERO = Decimal("0.00")
_CONTEXT = Context(prec=60, rounding=ROUND_HALF_UP, traps=[InvalidOperation])

_OPEN = "open"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class OverBudgetError(LedgerError):
    """Raised when an operation would push reserved + settled past the cap."""


class InvalidTransitionError(LedgerError):
    """Raised for duplicate, unknown, or already-closed step operations."""


def _money(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    try:
        rounded = number.quantize(_CENT, rounding=ROUND_HALF_UP, context=_CONTEXT)
    except InvalidOperation:
        raise ValueError(f"{name} is out of range: {value!r}") from None
    if not rounded:
        return _ZERO
    return rounded


def _identifier(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _fmt(value: Decimal) -> str:
    return format(value, ".2f")


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "cap": _fmt(self.cap),
            "reserved": _fmt(self.reserved),
            "settled": _fmt(self.settled),
            "available": _fmt(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    excess: Decimal


@dataclass(frozen=True)
class Reconciliation:
    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    still_on_hold: Decimal

    @property
    def left(self) -> Decimal:
        return self.holds + self.excess

    @property
    def right(self) -> Decimal:
        return self.settled + self.released + self.still_on_hold

    @property
    def difference(self) -> Decimal:
        return self.left - self.right

    @property
    def balanced(self) -> bool:
        return self.left == self.right


@dataclass
class _Step:
    hold: Decimal
    status: str = _OPEN


class WorkflowCostLedger:
    """Track a workflow budget with per-step holds, settlements and releases."""

    def __init__(self, workflow_id: str, workflow_cap_usd: object) -> None:
        self._workflow_id = _identifier("workflow_id", workflow_id)
        self._cap = _money("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._holds_total = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._excess = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def workflow_id(self) -> str:
        return self._workflow_id

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    def _open_holds(self, exclude: str | None = None) -> Decimal:
        total = _ZERO
        for step_id, step in self._steps.items():
            if step.status == _OPEN and step_id != exclude:
                total += step.hold
        return total

    def _record(self, action: str, step_id: str, amount: Decimal,
                released: Decimal = _ZERO, excess: Decimal = _ZERO) -> None:
        self._log.append(AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            excess=excess,
        ))

    def reserve(self, step_id: str, amount: object) -> None:
        """Place a hold of ``amount`` for a new step."""
        _identifier("step_id", step_id)
        hold = _money("amount", amount)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} is already reserved")
        reserved = self._open_holds()
        if reserved + self._settled + hold > self._cap:
            raise OverBudgetError(
                f"reserving {_fmt(hold)} for {step_id!r} exceeds cap {_fmt(self._cap)}"
                f" (reserved {_fmt(reserved)}, settled {_fmt(self._settled)})"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._holds_total += hold
        self._record("reserve", step_id, hold)

    def settle(self, step_id: str, charge: object) -> None:
        """Replace an open hold with the actual ``charge``.

        A charge below the hold refunds the remainder. A charge above the hold
        is accepted only if the free budget covers the excess.
        """
        step = self._open_step(step_id, "settle")
        actual = _money("charge", charge)
        others = self._open_holds(exclude=step_id)
        if others + self._settled + actual > self._cap:
            excess = actual - step.hold if actual > step.hold else _ZERO
            free = self._cap - others - self._settled
            raise OverBudgetError(
                f"charge {_fmt(actual)} for {step_id!r} exceeds its hold {_fmt(step.hold)}"
                f" by {_fmt(excess)}, but free budget is only {_fmt(free)}"
            )
        released = step.hold - actual if actual < step.hold else _ZERO
        excess = actual - step.hold if actual > step.hold else _ZERO
        step.status = _SETTLED
        self._settled += actual
        self._released += released
        self._excess += excess
        self._record("settle", step_id, actual, released=released, excess=excess)

    def release(self, step_id: str) -> None:
        """Release an open hold in full without any charge."""
        step = self._open_step(step_id, "release")
        step.status = _RELEASED
        self._released += step.hold
        self._record("release", step_id, step.hold, released=step.hold)

    def _open_step(self, step_id: str, action: str) -> _Step:
        _identifier("step_id", step_id)
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if step.status != _OPEN:
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: already {step.status}"
            )
        return step

    def snapshot(self) -> BalanceSnapshot:
        reserved = self._open_holds()
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            available=self._cap - reserved - self._settled,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reconcile(self) -> Reconciliation:
        return Reconciliation(
            holds=self._holds_total,
            excess=self._excess,
            settled=self._settled,
            released=self._released,
            still_on_hold=self._open_holds(),
        )
