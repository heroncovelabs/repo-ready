"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` owns a workflow budget cap.  Each step first
reserves a hold, then is either settled with its actual charge or released
without running.

Model
-----
For every step ``i`` with hold ``H_i``::

    settle(i, S_i):  settled += S_i
                     released += max(H_i - S_i, 0)   # partial refund
                     excess   += max(S_i - H_i, 0)   # charge above its hold
    release(i):      released += H_i                 # step cancelled

Commitments are ``reserved`` (sum of open holds) plus ``settled``.  A
reservation is refused when it would push commitments past the cap.  A
settlement above its hold is accepted only when the free budget covers the
excess: after the settlement, ``reserved + settled`` must still be within the
cap.  Otherwise the settlement is refused and nothing changes.

Reconciliation invariant (checked by :meth:`WorkflowCostLedger.reconcile`)::

    holds + excess == settled + released + still_on_hold

where ``holds`` is the sum of every hold ever reserved.

Rules
-----
* All amounts are :class:`decimal.Decimal`; floats and bools are rejected.
  Inputs are rounded half-up to whole cents.
* Negative amounts are rejected.  Zero amounts are allowed.
* A step id can be reserved only once for the life of the ledger.
* Only a step with an open hold can be settled or released.
* Only successful operations are written to the audit log, in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateReservationError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationReport",
    "UnreservedStepError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(Exception):
    """Base class for refused ledger operations."""


class OverBudgetError(LedgerError):
    """An operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """A step id has already been reserved."""


class UnreservedStepError(LedgerError):
    """A settle or release targets a step with no open hold."""


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    sequence: int
    action: str  # "reserve" | "settle" | "release"
    step_id: str
    amount: Decimal  # hold for reserve/release, actual charge for settle
    released: Decimal
    excess: Decimal


@dataclass(frozen=True)
class ReconciliationReport:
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
    open: bool = True


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite: {value!r}")
    if number < 0:
        raise ValueError(f"{name} must not be negative: {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise ValueError("step_id must be a non-empty string")
    return step_id


class WorkflowCostLedger:
    """Budget cap with per-step holds, settlements, releases and an audit log."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO  # sum of open holds
        self._settled = _ZERO  # sum of actual charges
        self._holds_total = _ZERO  # every hold ever reserved
        self._excess_total = _ZERO
        self._released_total = _ZERO
        self._log: list[AuditEntry] = []

    # ----- operations -------------------------------------------------

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        step_id = _check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step already reserved: {step_id}")
        if self._reserved + self._settled + hold > self._cap:
            raise OverBudgetError(
                f"hold {hold} for {step_id} exceeds available "
                f"{self._cap - self._reserved - self._settled}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        self._holds_total += hold
        self._record("reserve", step_id, hold, _ZERO, _ZERO)
        return self.snapshot()

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        step_id = _check_step_id(step_id)
        charge = _to_cents("actual", actual)
        step = self._open_step(step_id, "settle")
        excess = max(charge - step.hold, _ZERO)
        released = max(step.hold - charge, _ZERO)
        # Free budget after this hold is removed must cover the charge.
        if (self._reserved - step.hold) + (self._settled + charge) > self._cap:
            raise OverBudgetError(
                f"charge {charge} for {step_id} exceeds free budget "
                f"{self._cap - (self._reserved - step.hold) - self._settled}"
            )
        step.open = False
        self._reserved -= step.hold
        self._settled += charge
        self._excess_total += excess
        self._released_total += released
        self._record("settle", step_id, charge, released, excess)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        step_id = _check_step_id(step_id)
        step = self._open_step(step_id, "release")
        step.open = False
        self._reserved -= step.hold
        self._released_total += step.hold
        self._record("release", step_id, step.hold, step.hold, _ZERO)
        return self.snapshot()

    # ----- queries ----------------------------------------------------

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def reconcile(self) -> ReconciliationReport:
        return ReconciliationReport(
            holds=self._holds_total,
            excess=self._excess_total,
            settled=self._settled,
            released=self._released_total,
            on_hold=self._reserved,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    # ----- internals --------------------------------------------------

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None or not step.open:
            raise UnreservedStepError(f"cannot {action} step without open hold: {step_id}")
        return step

    def _record(
        self,
        action: str,
        step_id: str,
        amount: Decimal,
        released: Decimal,
        excess: Decimal,
    ) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                excess=excess,
            )
        )
