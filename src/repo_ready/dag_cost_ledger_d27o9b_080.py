"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a budget cap. Each step reserves a hold before it runs and is
later settled with its actual cost. Settling below the hold refunds the
remainder; settling above the hold is accepted only when the free budget
covers the excess, and the excess is counted in the reconciliation.

Invariants (all amounts are ``Decimal`` quantized to cents, half-up):

* ``reserved + settled <= cap`` at all times.
* ``holds_total + excess == settled + released + reserved`` (reconciliation),
  where ``holds_total`` is the sum of every hold ever placed, ``excess`` is the
  sum of charges above their hold, ``released`` is the sum of refunded
  remainders and ``reserved`` is the sum of holds still open.

Signs are checked on the raw value before any rounding, so a negative amount
such as ``-0.004`` is refused rather than rounding to ``-0.00``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

__all__ = [
    "CENT",
    "BudgetLedger",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "to_cents",
]

CENT = Decimal("0.01")

AmountInput = Union[str, int, Decimal]


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError):
    """An amount is not a finite, non-negative decimal value."""


class InvalidTransitionError(LedgerError):
    """A step operation does not fit the step's current state."""


class OverBudgetError(LedgerError):
    """An operation would push reserved plus settled past the cap."""


def to_cents(value: AmountInput) -> Decimal:
    """Parse ``value`` as an exact, non-negative amount and round it to cents.

    The sign is checked on the raw value before rounding. Floats are refused
    because they cannot represent cent amounts exactly.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        raise InvalidAmountError(f"amount must be str, int or Decimal, got {type(value).__name__}")
    try:
        raw = value if isinstance(value, Decimal) else Decimal(str(value))
    except InvalidOperation as exc:
        raise InvalidAmountError(f"invalid amount: {value!r}") from exc
    if not raw.is_finite():
        raise InvalidAmountError(f"amount must be finite: {value!r}")
    if raw < 0:
        raise InvalidAmountError(f"amount must not be negative: {value!r}")
    try:
        return raw.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise InvalidAmountError(f"amount out of range: {value!r}") from exc


@dataclass
class _Step:
    hold: Decimal
    settled: Decimal | None = None


@dataclass
class BudgetLedger:
    """Tracks a workflow cap, per-step holds, settlements and an audit log."""

    workflow_cap_usd: AmountInput
    _cap: Decimal = field(init=False)
    _steps: dict[str, _Step] = field(default_factory=dict, init=False)
    _log: list[dict[str, str | int]] = field(default_factory=list, init=False)
    _holds_total: Decimal = field(default=Decimal("0.00"), init=False)
    _excess: Decimal = field(default=Decimal("0.00"), init=False)
    _released: Decimal = field(default=Decimal("0.00"), init=False)

    def __post_init__(self) -> None:
        self._cap = to_cents(self.workflow_cap_usd)
        self._record("open", None, self._cap)

    # -- derived balances -------------------------------------------------
    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def reserved(self) -> Decimal:
        return sum((s.hold for s in self._steps.values() if s.settled is None), Decimal("0.00"))

    @property
    def settled(self) -> Decimal:
        return sum(
            (s.settled for s in self._steps.values() if s.settled is not None),
            Decimal("0.00"),
        )

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self.settled

    # -- operations -------------------------------------------------------
    def reserve(self, step_id: str, amount: AmountInput) -> Decimal:
        """Place a hold for ``step_id``. Refuses duplicates and over-commitment."""
        self._check_step_id(step_id)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step already reserved: {step_id}")
        hold = to_cents(amount)
        if hold > self.available:
            raise OverBudgetError(
                f"hold {hold} for {step_id} exceeds available {self.available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._holds_total += hold
        self._record("reserve", step_id, hold)
        return hold

    def settle(self, step_id: str, actual: AmountInput) -> Decimal:
        """Settle a reserved step with its actual cost.

        A charge below the hold releases the remainder. A charge above the hold
        is accepted only if the free budget covers the excess; otherwise it is
        refused and nothing changes. Returns the released remainder.
        """
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot settle unreserved step: {step_id}")
        if step.settled is not None:
            raise InvalidTransitionError(f"step already settled: {step_id}")
        charge = to_cents(actual)
        # Budget once this hold is replaced by the charge.
        projected = self._cap - (self.reserved - step.hold) - (self.settled + charge)
        if projected < 0:
            raise OverBudgetError(
                f"charge {charge} for {step_id} exceeds free budget "
                f"{self.available + step.hold}"
            )
        released = Decimal("0.00")
        excess = Decimal("0.00")
        if charge <= step.hold:
            released = step.hold - charge
        else:
            excess = charge - step.hold
        step.settled = charge
        self._released += released
        self._excess += excess
        self._record("settle", step_id, charge)
        if released:
            self._record("release", step_id, released)
        if excess:
            self._record("excess", step_id, excess)
        return released

    # -- reporting --------------------------------------------------------
    def snapshot(self) -> dict[str, str]:
        """Deterministic balance snapshot with cent-quantized string amounts."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }

    def audit_log(self) -> list[dict[str, str | int]]:
        """Ordered audit entries (copies)."""
        return [dict(entry) for entry in self._log]

    def reconcile(self) -> dict[str, str | bool]:
        """Check holds + excess == settled + released + still on hold."""
        left = self._holds_total + self._excess
        right = self.settled + self._released + self.reserved
        return {
            "holds_total": str(self._holds_total),
            "excess": str(self._excess),
            "settled": str(self.settled),
            "released": str(self._released),
            "reserved": str(self.reserved),
            "balanced": left == right,
        }

    # -- internals --------------------------------------------------------
    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise InvalidTransitionError("step_id must be a non-empty string")

    def _record(self, action: str, step_id: str | None, amount: Decimal) -> None:
        entry: dict[str, str | int] = {
            "seq": len(self._log) + 1,
            "action": action,
            "step_id": step_id or "",
            "amount": str(amount),
        }
        self._log.append(entry)
