"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap. Each step first *reserves* a hold against the
cap, then *settles* once its actual cost is known. Settlement releases the
unused part of the hold (partial refund) back to the free budget.

Rules
-----
* All money is :class:`decimal.Decimal`; floats are rejected. Amounts are
  quantized to whole cents with ``ROUND_HALF_UP``.
* ``reserved + settled <= workflow_cap_usd`` at all times.
* ``available = workflow_cap_usd - reserved - settled``.
* A settlement at or below its hold is accepted; the difference is released.
* A settlement above its hold is accepted only if the free budget
  (``available``) covers the excess. The excess is then charged on top of
  the hold and counted explicitly in :meth:`CostLedger.reconcile`.
* Reconciliation invariant::

      holds + excess == settled + released + still_on_hold

  where ``holds`` is the sum of all reservations ever accepted, ``excess``
  the overruns accepted at settlement, ``settled`` the total actual charges,
  ``released`` the refunded remainders, and ``still_on_hold`` the open holds.

Refused operations raise :class:`LedgerError` subclasses and leave the
ledger unchanged; only accepted operations are written to the audit log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Optional, Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "DuplicateReservation",
    "InsufficientBudget",
    "InvalidTransition",
    "LedgerError",
    "Reconciliation",
    "StepRecord",
    "quantize_cents",
]

_CENT = Decimal("0.01")

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for all refused ledger operations."""


class InsufficientBudget(LedgerError):
    """Operation would push committed spend past the workflow cap."""


class DuplicateReservation(LedgerError):
    """A step id already has (or had) a reservation."""


class InvalidTransition(LedgerError):
    """Operation not allowed in the step's current state (e.g. unreserved)."""


def quantize_cents(value: AmountInput) -> Decimal:
    """Return ``value`` as a non-negative-checked Decimal rounded to cents.

    Accepts ``Decimal``, ``int`` or ``str``. Rejects ``float``, ``bool``,
    non-finite values, and anything not parseable as a Decimal. Negative
    values are rejected by the caller-facing checks, not silently clamped.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"amount must be Decimal, int or str, not {type(value).__name__}")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise LedgerError(f"invalid amount: {value!r}") from exc
    if not dec.is_finite():
        raise LedgerError(f"amount must be finite: {value!r}")
    return dec.quantize(_CENT, rounding=ROUND_HALF_UP)


def _non_negative(value: AmountInput, what: str) -> Decimal:
    dec = quantize_cents(value)
    raw = value if isinstance(value, Decimal) else Decimal(value)
    if raw < 0:  # checked before rounding so -0.001 is refused, not zeroed
        raise LedgerError(f"{what} must not be negative: {value!r}")
    return dec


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
    seq: int
    action: str  # "cap", "reserve" or "settle"
    step_id: Optional[str]
    amount: Decimal
    snapshot: BalanceSnapshot


@dataclass
class StepRecord:
    step_id: str
    hold: Decimal
    state: str = "reserved"  # "reserved" or "settled"
    actual: Optional[Decimal] = None
    released: Decimal = Decimal("0.00")
    excess: Decimal = Decimal("0.00")


@dataclass(frozen=True)
class Reconciliation:
    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    still_on_hold: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.still_on_hold


@dataclass
class CostLedger:
    workflow_cap_usd: AmountInput
    _cap: Decimal = field(init=False)
    _steps: Dict[str, StepRecord] = field(init=False, default_factory=dict)
    _log: List[AuditEntry] = field(init=False, default_factory=list)
    _total_holds: Decimal = field(init=False, default=Decimal("0.00"))
    _total_excess: Decimal = field(init=False, default=Decimal("0.00"))

    def __post_init__(self) -> None:
        self._cap = _non_negative(self.workflow_cap_usd, "workflow_cap_usd")
        self._record("cap", None, self._cap)

    # -- derived balances -------------------------------------------------
    def _reserved(self) -> Decimal:
        total = sum(
            (s.hold for s in self._steps.values() if s.state == "reserved"),
            Decimal("0.00"),
        )
        return Decimal(total).quantize(_CENT)

    def _settled(self) -> Decimal:
        total = sum(
            (s.actual for s in self._steps.values() if s.actual is not None),
            Decimal("0.00"),
        )
        return Decimal(total).quantize(_CENT)

    def snapshot(self) -> BalanceSnapshot:
        reserved = self._reserved()
        settled = self._settled()
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    # -- operations -------------------------------------------------------
    def reserve(self, step_id: str, amount: AmountInput) -> BalanceSnapshot:
        self._check_step_id(step_id)
        hold = _non_negative(amount, "reservation")
        if step_id in self._steps:
            raise DuplicateReservation(f"step already reserved: {step_id!r}")
        available = self.snapshot().available
        if hold > available:
            raise InsufficientBudget(
                f"reservation {hold} exceeds available {available} for step {step_id!r}"
            )
        self._steps[step_id] = StepRecord(step_id=step_id, hold=hold)
        self._total_holds += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: AmountInput) -> BalanceSnapshot:
        self._check_step_id(step_id)
        cost = _non_negative(actual, "actual charge")
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransition(f"cannot settle unreserved step: {step_id!r}")
        if step.state != "reserved":
            raise InvalidTransition(f"step already settled: {step_id!r}")

        if cost <= step.hold:
            step.released = step.hold - cost
            step.excess = Decimal("0.00")
        else:
            excess = cost - step.hold
            free = self.snapshot().available
            if excess > free:
                raise InsufficientBudget(
                    f"excess {excess} exceeds free budget {free} for step {step_id!r}"
                )
            step.released = Decimal("0.00")
            step.excess = excess
            self._total_excess += excess

        step.actual = cost
        step.state = "settled"
        return self._record("settle", step_id, cost)

    def reconcile(self) -> Reconciliation:
        released = sum(
            (s.released for s in self._steps.values() if s.state == "settled"),
            Decimal("0.00"),
        )
        still_on_hold = sum(
            (s.hold for s in self._steps.values() if s.state == "reserved"),
            Decimal("0.00"),
        )
        return Reconciliation(
            holds=Decimal(self._total_holds).quantize(_CENT),
            excess=Decimal(self._total_excess).quantize(_CENT),
            settled=self._settled(),
            released=Decimal(released).quantize(_CENT),
            still_on_hold=Decimal(still_on_hold).quantize(_CENT),
        )

    def step(self, step_id: str) -> Optional[StepRecord]:
        return self._steps.get(step_id)

    @property
    def audit_log(self) -> List[AuditEntry]:
        return list(self._log)

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")

    def _record(self, action: str, step_id: Optional[str], amount: Decimal) -> BalanceSnapshot:
        snap = self.snapshot()
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                snapshot=snap,
            )
        )
        return snap
