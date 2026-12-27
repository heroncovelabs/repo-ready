"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap in USD.  Each step reserves a hold before it
runs; the hold counts against the cap immediately.  When the step finishes it
is settled with its actual charge.  The charge may not exceed its hold (a
charge above its hold is refused), and the unused part of the hold is released
back to the budget.  A step may also be released without any charge.

Model
-----
::

    reserved   = sum of holds of open steps
    settled    = sum of actual charges of settled steps
    available  = cap - reserved - settled
    released   = sum of (hold - charge) for settled steps + holds of cancelled steps

Invariant (checked by :meth:`WorkflowCostLedger.reconcile`)::

    total_holds = settled + released + reserved

where ``total_holds`` is the sum of every hold ever granted.  Because a charge
above its hold is refused, no excess is ever recorded and the identity holds
exactly.

All money is :class:`decimal.Decimal`, quantized to cents with ROUND_HALF_UP.
Floats and booleans are rejected.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "Reconciliation",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised for invalid amounts, invalid transitions, or over-budget requests."""


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite: {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


def _check_amount(name: str, value: object) -> Decimal:
    amount = _to_cents(name, value)
    if amount < 0:
        raise LedgerError(f"{name} must not be negative: {amount}")
    return amount


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass(frozen=True)
class Reconciliation:
    total_holds: Decimal
    settled: Decimal
    released: Decimal
    reserved: Decimal

    @property
    def balanced(self) -> bool:
        return self.total_holds == self.settled + self.released + self.reserved


@dataclass
class _Step:
    hold: Decimal
    state: str  # "reserved" | "settled" | "released"
    charge: Decimal = _ZERO


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow.  Amounts are USD, exact to the cent."""

    workflow_id: str
    workflow_cap_usd: Decimal
    _steps: dict[str, _Step] = field(default_factory=dict, init=False, repr=False)
    _settled: Decimal = field(default=_ZERO, init=False, repr=False)
    _released: Decimal = field(default=_ZERO, init=False, repr=False)
    _total_holds: Decimal = field(default=_ZERO, init=False, repr=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.workflow_id, str) or not self.workflow_id:
            raise LedgerError("workflow_id must be a non-empty string")
        self.workflow_cap_usd = _check_amount("workflow_cap_usd", self.workflow_cap_usd)

    # -- queries -----------------------------------------------------------

    def _reserved(self) -> Decimal:
        return sum(
            (s.hold for s in self._steps.values() if s.state == "reserved"), _ZERO
        )

    def snapshot(self) -> BalanceSnapshot:
        reserved = self._reserved()
        return BalanceSnapshot(
            cap=self.workflow_cap_usd,
            reserved=reserved,
            settled=self._settled,
            available=self.workflow_cap_usd - reserved - self._settled,
        )

    def reconcile(self) -> Reconciliation:
        """Return the reconciliation; raise :class:`LedgerError` if it does not balance."""
        result = Reconciliation(
            total_holds=self._total_holds,
            settled=self._settled,
            released=self._released,
            reserved=self._reserved(),
        )
        if not result.balanced:
            raise LedgerError(f"ledger does not reconcile: {result}")
        return result

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> str | None:
        step = self._steps.get(step_id)
        return None if step is None else step.state

    # -- transitions -------------------------------------------------------

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold for ``step_id``.  Refused if it would exceed the cap."""
        self._check_step_id(step_id)
        hold = _check_amount("amount", amount)
        if step_id in self._steps:
            raise LedgerError(
                f"step {step_id!r} already has a reservation ({self._steps[step_id].state})"
            )
        snap = self.snapshot()
        if hold > snap.available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {snap.available}"
            )
        self._steps[step_id] = _Step(hold=hold, state="reserved")
        self._total_holds += hold
        self._record("reserve", step_id, hold, _ZERO)
        return hold

    def settle(self, step_id: str, charge: object) -> Decimal:
        """Settle an open step with its actual charge; the rest of the hold is released.

        Returns the amount released back to the budget.
        """
        step = self._open_step(step_id, "settle")
        actual = _check_amount("charge", charge)
        if actual > step.hold:
            raise LedgerError(
                f"charge {actual} for step {step_id!r} exceeds its hold {step.hold}"
            )
        refund = step.hold - actual
        step.state = "settled"
        step.charge = actual
        self._settled += actual
        self._released += refund
        self._record("settle", step_id, actual, refund)
        return refund

    def release(self, step_id: str) -> Decimal:
        """Cancel an open step without charge, releasing its whole hold."""
        step = self._open_step(step_id, "release")
        refund = step.hold
        step.state = "released"
        self._released += refund
        self._record("release", step_id, _ZERO, refund)
        return refund

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _check_step_id(step_id: object) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")

    def _open_step(self, step_id: str, action: str) -> _Step:
        self._check_step_id(step_id)
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state != "reserved":
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=self.snapshot(),
            )
        )
