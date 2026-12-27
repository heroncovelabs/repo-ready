"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget cap.  Each step first
reserves a hold, then is settled with its actual charge (or released without
a charge).  All money is :class:`decimal.Decimal`; floats are rejected.

Rules
-----
* Amounts are checked for sign on the raw value *before* any rounding, so
  ``-0.004`` is refused as negative rather than rounded to ``-0.00``.
  Accepted amounts are rounded half-up to cents.
* A reservation must be strictly positive after rounding and may not push
  ``settled + reserved`` past the cap.  A step may be reserved only once.
* Settling charges the actual amount.  When the charge is below the hold the
  remainder is refunded (``released``).  When the charge is above the hold the
  excess is accepted only if the free budget covers it, i.e. the total
  ``settled + still-on-hold`` after settlement must not exceed the cap.
* Only open holds can be settled or released.  Unknown steps, already-settled
  or already-released steps are refused.

Reconciliation
--------------
Over the life of the ledger::

    holds + excess == settled + released + still_on_hold

where ``holds`` is the sum of every reservation, ``excess`` the overage of
charges above their hold, ``settled`` the sum of actual charges, ``released``
the refunded remainders and ``still_on_hold`` the open holds.

Only the standard library is used.  The module is deterministic: there are no
timestamps in snapshots or audit entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal, InvalidOperation, localcontext
from typing import Dict, List, Tuple, Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "DuplicateReservationError",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "ReconciliationError",
    "ReconciliationReport",
    "UnknownStepError",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")
_CONTEXT = Context(prec=60, rounding=ROUND_HALF_UP)

AmountInput = Union[Decimal, int, str]


class LedgerError(Exception):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError, ValueError):
    """An amount is not a finite, correctly-typed, in-range Decimal value."""


class BudgetExceededError(LedgerError):
    """An operation would push committed spend past the workflow cap."""


class DuplicateReservationError(LedgerError):
    """A step already has a reservation (open, settled or released)."""


class UnknownStepError(LedgerError):
    """A step has never been reserved."""


class InvalidTransitionError(LedgerError):
    """A step is not in a state that allows the requested operation."""


class ReconciliationError(LedgerError):
    """The ledger identity ``holds + excess == settled + released + on_hold`` fails."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all cent-quantized Decimals."""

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
    """One successful ledger transition, in the order it happened."""

    seq: int
    action: str  # "reserve" | "settle" | "release"
    step_id: str
    amount: Decimal
    excess: Decimal
    refund: Decimal
    snapshot: BalanceSnapshot


@dataclass(frozen=True)
class ReconciliationReport:
    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    still_on_hold: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.still_on_hold


@dataclass
class _Step:
    hold: Decimal
    state: str = "open"  # "open" | "settled" | "released"
    actual: Decimal = Decimal("0.00")
    excess: Decimal = Decimal("0.00")
    refund: Decimal = Decimal("0.00")


def _to_cents(value: AmountInput, name: str, *, allow_zero: bool) -> Decimal:
    """Validate sign on the raw value, then round half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(
            f"{name} must be Decimal, int or str, not {type(value).__name__}"
        )
    try:
        raw = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise InvalidAmountError(f"{name} is not a valid decimal: {value!r}") from exc
    if not raw.is_finite():
        raise InvalidAmountError(f"{name} must be finite: {value!r}")
    # Sign check on the unrounded value: -0.004 must not slip through as -0.00.
    if raw < 0:
        raise InvalidAmountError(f"{name} must not be negative: {value!r}")
    with localcontext(_CONTEXT):
        cents = raw.quantize(CENT, rounding=ROUND_HALF_UP)
    if cents == 0 and not allow_zero:
        raise InvalidAmountError(f"{name} must be positive after rounding to cents: {value!r}")
    return cents


def _require_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise InvalidAmountError("step_id must be a non-empty string")
    return step_id


class WorkflowCostLedger:
    """Budget ledger for one multi-step workflow."""

    def __init__(self, workflow_cap_usd: AmountInput) -> None:
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd", allow_zero=True)
        self._steps: Dict[str, _Step] = {}
        self._log: List[AuditEntry] = []

    # ----- derived balances -------------------------------------------------
    def _totals(self) -> Tuple[Decimal, Decimal]:
        """Return ``(reserved, settled)`` computed from step records."""
        reserved = Decimal("0.00")
        settled = Decimal("0.00")
        with localcontext(_CONTEXT):
            for step in self._steps.values():
                if step.state == "open":
                    reserved += step.hold
                elif step.state == "settled":
                    settled += step.actual
        return reserved, settled

    def snapshot(self) -> BalanceSnapshot:
        reserved, settled = self._totals()
        with localcontext(_CONTEXT):
            available = self._cap - reserved - settled
        return BalanceSnapshot(self._cap, reserved, settled, available)

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def _record(
        self,
        action: str,
        step_id: str,
        amount: Decimal,
        excess: Decimal,
        refund: Decimal,
    ) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                excess=excess,
                refund=refund,
                snapshot=self.snapshot(),
            )
        )

    # ----- transitions ------------------------------------------------------
    def reserve(self, step_id: str, amount: AmountInput) -> BalanceSnapshot:
        step_id = _require_step_id(step_id)
        hold = _to_cents(amount, "amount", allow_zero=False)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} already has a reservation")
        reserved, settled = self._totals()
        with localcontext(_CONTEXT):
            if settled + reserved + hold > self._cap:
                raise BudgetExceededError(
                    f"reserving {hold} for {step_id!r} exceeds cap {self._cap}"
                )
        self._steps[step_id] = _Step(hold=hold)
        self._record("reserve", step_id, hold, Decimal("0.00"), Decimal("0.00"))
        return self.snapshot()

    def settle(self, step_id: str, actual: AmountInput) -> BalanceSnapshot:
        step_id = _require_step_id(step_id)
        charge = _to_cents(actual, "actual", allow_zero=True)
        step = self._require_open(step_id, "settle")
        zero = Decimal("0.00")
        with localcontext(_CONTEXT):
            excess = charge - step.hold if charge > step.hold else zero
            refund = step.hold - charge if charge < step.hold else zero
            # Settling replaces this hold with the charge; the excess must fit
            # in the free budget, i.e. the total committed stays within cap.
            reserved, settled = self._totals()
            new_committed = (settled + charge) + (reserved - step.hold)
            if new_committed > self._cap:
                raise BudgetExceededError(
                    f"charge {charge} for {step_id!r} exceeds free budget "
                    f"(cap {self._cap})"
                )
        step.state = "settled"
        step.actual = charge
        step.excess = excess
        step.refund = refund
        self._record("settle", step_id, charge, excess, refund)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel an open hold without a charge; the full hold is refunded."""
        step_id = _require_step_id(step_id)
        step = self._require_open(step_id, "release")
        step.state = "released"
        step.refund = step.hold
        self._record("release", step_id, step.hold, Decimal("0.00"), step.hold)
        return self.snapshot()

    def _require_open(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise UnknownStepError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != "open":
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: state is {step.state}"
            )
        return step

    # ----- reconciliation ---------------------------------------------------
    def reconcile(self) -> ReconciliationReport:
        """Return the ledger identity components; raise if they disagree."""
        holds = Decimal("0.00")
        excess = Decimal("0.00")
        settled = Decimal("0.00")
        released = Decimal("0.00")
        on_hold = Decimal("0.00")
        with localcontext(_CONTEXT):
            for step in self._steps.values():
                holds += step.hold
                excess += step.excess
                released += step.refund
                if step.state == "open":
                    on_hold += step.hold
                elif step.state == "settled":
                    settled += step.actual
        report = ReconciliationReport(holds, excess, settled, released, on_hold)
        if not report.balanced:
            raise ReconciliationError(
                f"holds {holds} + excess {excess} != settled {settled} "
                f"+ released {released} + on_hold {on_hold}"
            )
        return report
