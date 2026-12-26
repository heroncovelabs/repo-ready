"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap. Each step first *reserves* a hold, then is
*settled* with its actual charge. Settling below the hold releases the
remainder back to the budget. Settling above the hold is accepted only when
the free budget covers the excess; the excess is then counted by the ledger.

Invariants (all amounts are cents, ``Decimal`` only, rounded half-up)::

    reserved  = sum of open holds
    settled   = sum of actual charges
    available = cap - reserved - settled
    available >= 0 at all times

    total_holds + total_excess = settled + total_released + reserved

``reconcile()`` checks the last identity.  Floats are rejected everywhere.
Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Optional, Tuple

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "LedgerError",
    "ReconciliationReport",
    "quantize_cents",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would break a ledger rule. State is unchanged."""


def quantize_cents(name: str, value: object) -> Decimal:
    """Return ``value`` as a finite, non-negative-checked Decimal rounded to cents.

    Accepts ``Decimal``, ``int`` or ``str``. Floats and bools are rejected.
    Rounding is half-up to two places.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite: {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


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
    action: str  # "reserve" or "settle"
    step_id: str
    amount: Decimal  # hold for reserve; actual charge for settle
    released: Decimal
    excess: Decimal


@dataclass(frozen=True)
class ReconciliationReport:
    total_holds: Decimal
    total_excess: Decimal
    settled: Decimal
    released: Decimal
    reserved: Decimal
    balanced: bool


@dataclass
class _Step:
    hold: Decimal
    state: str = "reserved"  # "reserved" -> "settled"
    actual: Optional[Decimal] = None


@dataclass
class DagCostLedger:
    """Budget ledger for one workflow.

    ``reserve(step_id, hold)`` places a hold; ``settle(step_id, actual)``
    finalises it. Every mutation appends to :attr:`audit_log`.
    """

    workflow_cap_usd: Decimal
    _steps: Dict[str, _Step] = field(default_factory=dict, init=False, repr=False)
    _log: List[AuditEntry] = field(default_factory=list, init=False, repr=False)
    _total_holds: Decimal = field(default=_ZERO, init=False, repr=False)
    _total_excess: Decimal = field(default=_ZERO, init=False, repr=False)
    _total_released: Decimal = field(default=_ZERO, init=False, repr=False)
    _reserved: Decimal = field(default=_ZERO, init=False, repr=False)
    _settled: Decimal = field(default=_ZERO, init=False, repr=False)

    def __post_init__(self) -> None:
        cap = quantize_cents("workflow_cap_usd", self.workflow_cap_usd)
        if cap < 0:
            raise LedgerError("workflow_cap_usd must not be negative")
        self.workflow_cap_usd = cap

    # -- queries -----------------------------------------------------------

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self.workflow_cap_usd,
            reserved=self._reserved,
            settled=self._settled,
            available=self._available(),
        )

    def reconcile(self) -> ReconciliationReport:
        """Check ``holds + excess == settled + released + still on hold``."""
        lhs = self._total_holds + self._total_excess
        rhs = self._settled + self._total_released + self._reserved
        report = ReconciliationReport(
            total_holds=self._total_holds,
            total_excess=self._total_excess,
            settled=self._settled,
            released=self._total_released,
            reserved=self._reserved,
            balanced=lhs == rhs,
        )
        if not report.balanced:
            raise LedgerError(f"ledger does not reconcile: lhs={lhs} rhs={rhs}")
        return report

    # -- mutations ---------------------------------------------------------

    def reserve(self, step_id: str, hold: object) -> AuditEntry:
        """Place a hold for ``step_id``. Refuses duplicates and over-commitment."""
        _check_step_id(step_id)
        amount = quantize_cents("hold", hold)
        if amount < 0:
            raise LedgerError("hold must not be negative")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if amount > self._available():
            raise LedgerError(
                f"hold {amount} for step {step_id!r} exceeds available budget {self._available()}"
            )
        self._steps[step_id] = _Step(hold=amount)
        self._reserved += amount
        self._total_holds += amount
        return self._append("reserve", step_id, amount, _ZERO, _ZERO)

    def settle(self, step_id: str, actual: object) -> AuditEntry:
        """Finalise an open hold with the actual charge.

        Below the hold: the remainder is released. Above the hold: the excess
        is charged only if the free budget covers it; otherwise refused.
        """
        _check_step_id(step_id)
        charge = quantize_cents("actual", actual)
        if charge < 0:
            raise LedgerError("actual charge must not be negative")
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"step {step_id!r} has no reservation to settle")
        if step.state != "reserved":
            raise LedgerError(f"step {step_id!r} is already settled")

        hold = step.hold
        if charge <= hold:
            released = hold - charge
            excess = _ZERO
        else:
            released = _ZERO
            excess = charge - hold
            # Dropping this hold frees it; the excess must fit in what remains.
            free = self._available()
            if excess > free:
                raise LedgerError(
                    f"excess {excess} for step {step_id!r} exceeds free budget {free}"
                )

        self._reserved -= hold
        self._settled += charge
        self._total_released += released
        self._total_excess += excess
        step.state = "settled"
        step.actual = charge
        return self._append("settle", step_id, charge, released, excess)

    # -- internals ---------------------------------------------------------

    def _available(self) -> Decimal:
        return self.workflow_cap_usd - self._reserved - self._settled

    def _append(
        self, action: str, step_id: str, amount: Decimal, released: Decimal, excess: Decimal
    ) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            excess=excess,
        )
        self._log.append(entry)
        return entry


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str) or not step_id:
        raise LedgerError("step_id must be a non-empty string")
