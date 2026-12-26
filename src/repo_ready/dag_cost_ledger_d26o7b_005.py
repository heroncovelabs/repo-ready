"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a workflow budget cap.  Each step first
places a reservation *hold* for its estimated cost; the step is later
*settled* with its actual cost.

Rules
-----
* All money is :class:`decimal.Decimal`, quantized to cents with
  ``ROUND_HALF_UP``.  Floats and booleans are rejected.
* ``reserved + settled + available == cap`` at all times, where
  ``available = cap - reserved - settled``.  A hold is refused when its amount
  exceeds ``available``.
* Settling a step with an actual cost at or below its hold settles the actual
  cost and releases the remainder back to the budget.
* Settling a step with an actual cost above its hold is accepted only if the
  free budget covers the excess (``excess <= available`` before settlement).
  The excess is counted as settled spend; nothing is released.  Otherwise the
  settlement is refused and the ledger is left unchanged.
* Reconciliation identity, checked by :meth:`WorkflowCostLedger.reconcile`::

      holds_total + excess_total == settled + released + open_holds

  where ``holds_total`` is the sum of every hold ever placed.

Every accepted operation appends an ordered :class:`AuditEntry`.  Only the
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "LedgerError",
    "ReconciliationReport",
    "StepStateError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the free workflow budget."""


class StepStateError(LedgerError):
    """A step transition is invalid (duplicate, unknown, or already closed)."""


def _to_cents(name: str, value: object, *, allow_negative: bool = False) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < 0 and not allow_negative:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time budget position; all fields are cent-quantized Decimals."""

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
    """One ordered ledger event."""

    seq: int
    event: str  # "cap", "reserve", "settle"
    step_id: str | None
    amount: Decimal
    excess: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass(frozen=True)
class ReconciliationReport:
    holds_total: Decimal
    excess_total: Decimal
    settled: Decimal
    released: Decimal
    open_holds: Decimal
    balanced: bool


@dataclass
class _Step:
    hold: Decimal
    status: str  # "open" or "settled"


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow.  Create with ``workflow_cap_usd``."""

    workflow_cap_usd: Decimal | int | str
    _cap: Decimal = field(init=False)
    _reserved: Decimal = field(init=False, default=_ZERO)
    _settled: Decimal = field(init=False, default=_ZERO)
    _holds_total: Decimal = field(init=False, default=_ZERO)
    _excess_total: Decimal = field(init=False, default=_ZERO)
    _released_total: Decimal = field(init=False, default=_ZERO)
    _steps: dict[str, _Step] = field(init=False, default_factory=dict)
    _log: list[AuditEntry] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self._cap = _to_cents("workflow_cap_usd", self.workflow_cap_usd)
        self._record("cap", None, _ZERO, _ZERO, _ZERO)

    # ----- helpers -------------------------------------------------------
    def _available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def _snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(self._cap, self._reserved, self._settled, self._available())

    def _record(
        self,
        event: str,
        step_id: str | None,
        amount: Decimal,
        excess: Decimal,
        released: Decimal,
    ) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                event=event,
                step_id=step_id,
                amount=amount,
                excess=excess,
                released=released,
                balance=self._snapshot(),
            )
        )

    @staticmethod
    def _check_step_id(step_id: object) -> str:
        if not isinstance(step_id, str) or not step_id:
            raise ValueError(f"step_id must be a non-empty string, got {step_id!r}")
        return step_id

    # ----- operations ----------------------------------------------------
    def reserve(self, step_id: str, amount: AmountInput) -> BalanceSnapshot:
        """Place a hold for ``step_id``.  Refused if it exceeds the free budget."""
        step_id = self._check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise StepStateError(f"step {step_id!r} already has a reservation")
        if hold > self._available():
            raise BudgetExceededError(
                f"hold {hold} for step {step_id!r} exceeds available {self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold, status="open")
        self._reserved += hold
        self._holds_total += hold
        self._record("reserve", step_id, hold, _ZERO, _ZERO)
        return self._snapshot()

    def settle(self, step_id: str, actual: AmountInput) -> BalanceSnapshot:
        """Settle an open step with its actual cost; release any remainder."""
        step_id = self._check_step_id(step_id)
        charge = _to_cents("actual", actual)
        step = self._steps.get(step_id)
        if step is None:
            raise StepStateError(f"step {step_id!r} has no reservation to settle")
        if step.status != "open":
            raise StepStateError(f"step {step_id!r} is already settled")

        excess = _ZERO
        released = _ZERO
        if charge > step.hold:
            excess = charge - step.hold
            if excess > self._available():
                raise BudgetExceededError(
                    f"excess {excess} for step {step_id!r} exceeds free budget "
                    f"{self._available()}"
                )
        else:
            released = step.hold - charge

        self._reserved -= step.hold
        self._settled += charge
        self._excess_total += excess
        self._released_total += released
        step.status = "settled"
        self._record("settle", step_id, charge, excess, released)
        return self._snapshot()

    # ----- queries -------------------------------------------------------
    def balance(self) -> BalanceSnapshot:
        return self._snapshot()

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reconcile(self) -> ReconciliationReport:
        open_holds = sum(
            (s.hold for s in self._steps.values() if s.status == "open"), _ZERO
        )
        left = self._holds_total + self._excess_total
        right = self._settled + self._released_total + open_holds
        return ReconciliationReport(
            holds_total=self._holds_total,
            excess_total=self._excess_total,
            settled=self._settled,
            released=self._released_total,
            open_holds=open_holds,
            balanced=(left == right and self._reserved == open_holds),
        )
