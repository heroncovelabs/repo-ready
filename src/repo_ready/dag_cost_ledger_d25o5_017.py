"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

:class:`DagCostLedger` tracks a workflow budget cap in USD.  Each step first
places a reservation hold for its estimated cost (:meth:`DagCostLedger.reserve`)
and later either settles with its actual charge (:meth:`DagCostLedger.settle`),
which releases any unused remainder of the hold as a refund, or cancels the hold
entirely (:meth:`DagCostLedger.release`).

All money is :class:`decimal.Decimal`, rounded half-up to whole cents on input.
Floats are rejected so that no binary rounding error can enter the ledger.

Balances:

- ``reserved``: sum of holds on steps that are still open;
- ``settled``: sum of actual charges on settled steps;
- ``released``: sum of refunded remainders and cancelled holds;
- ``available``: ``cap - reserved - settled``.

Invariant: ``reserved + settled <= cap`` at all times, so an over-committing
reservation or an overrun settlement is refused before any state changes.

Every successful mutation appends an :class:`AuditEntry` with a sequence number
starting at 1, so the audit log is ordered and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "DuplicateStepError",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "UnknownStepError",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

_OPEN = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for all ledger errors."""


class InvalidAmountError(LedgerError):
    """An amount or cap is not a finite, non-negative (or positive cap) Decimal value."""


class OverBudgetError(LedgerError):
    """A reservation or settlement would exceed the cap or the step's hold."""


class DuplicateStepError(LedgerError):
    """A step already has a reservation in this ledger."""


class UnknownStepError(LedgerError):
    """A step was never reserved in this ledger."""


class InvalidTransitionError(LedgerError):
    """A step is not in the state required by the requested operation."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all quantized to cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ledger mutation: ``action`` is reserve, settle, refund, or release."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal


@dataclass
class _Step:
    step_id: str
    hold: Decimal
    state: str = _OPEN
    charged: Decimal = ZERO
    refunded: Decimal = ZERO


def _money(value: object, field_name: str) -> Decimal:
    """Parse ``value`` into a finite, non-negative Decimal rounded to cents."""
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        raise InvalidAmountError(f"{field_name} must be a str, int or Decimal, got {value!r}")
    try:
        amount = Decimal(value) if not isinstance(value, str) else Decimal(value.strip())
    except (InvalidOperation, ValueError):
        raise InvalidAmountError(f"{field_name} is not a valid decimal: {value!r}") from None
    if not amount.is_finite():
        raise InvalidAmountError(f"{field_name} must be finite, got {value!r}")
    if amount < 0:
        raise InvalidAmountError(f"{field_name} must not be negative, got {value!r}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise InvalidAmountError(f"{field_name} is too large: {value!r}") from None


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidAmountError(f"step_id must be a non-empty string, got {value!r}")
    return value.strip()


class DagCostLedger:
    """Budget ledger for one workflow with per-step reservation holds."""

    def __init__(self, workflow_cap_usd: object) -> None:
        cap = _money(workflow_cap_usd, "workflow_cap_usd")
        if cap <= 0:
            raise InvalidAmountError(f"workflow_cap_usd must be positive, got {workflow_cap_usd!r}")
        self._cap = cap
        self._steps: dict[str, _Step] = {}
        self._reserved = ZERO
        self._settled = ZERO
        self._released = ZERO
        self._log: list[AuditEntry] = []

    # ----------------------------------------------------------------- helpers
    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    def _get(self, step_id: object) -> _Step:
        sid = _step_id(step_id)
        step = self._steps.get(sid)
        if step is None:
            raise UnknownStepError(f"step {sid!r} has no reservation")
        return step

    # --------------------------------------------------------------- mutations
    def reserve(self, step_id: object, amount: object) -> None:
        """Place a hold of ``amount`` for a new step; refuse if it exceeds the cap."""
        sid = _step_id(step_id)
        hold = _money(amount, "amount")
        if sid in self._steps:
            raise DuplicateStepError(f"step {sid!r} is already reserved")
        if self._reserved + self._settled + hold > self._cap:
            raise OverBudgetError(
                f"reserving {hold} for {sid!r} exceeds cap {self._cap} "
                f"(reserved {self._reserved}, settled {self._settled})"
            )
        self._steps[sid] = _Step(sid, hold)
        self._reserved += hold
        self._record("reserve", sid, hold)

    def settle(self, step_id: object, actual: object) -> Decimal:
        """Charge ``actual`` against an open hold and refund the remainder.

        Returns the refunded remainder.  ``actual`` may not exceed the hold.
        """
        step = self._get(step_id)
        if step.state != _OPEN:
            raise InvalidTransitionError(f"step {step.step_id!r} is {step.state}, cannot settle")
        charge = _money(actual, "actual")
        if charge > step.hold:
            raise OverBudgetError(
                f"actual {charge} for {step.step_id!r} exceeds its hold {step.hold}"
            )
        refund = step.hold - charge
        self._reserved -= step.hold
        self._settled += charge
        self._released += refund
        step.state = _SETTLED
        step.charged = charge
        step.refunded = refund
        self._record("settle", step.step_id, charge)
        if refund > 0:
            self._record("refund", step.step_id, refund)
        return refund

    def release(self, step_id: object) -> Decimal:
        """Cancel an open hold without any charge; returns the released amount."""
        step = self._get(step_id)
        if step.state != _OPEN:
            raise InvalidTransitionError(f"step {step.step_id!r} is {step.state}, cannot release")
        self._reserved -= step.hold
        self._released += step.hold
        step.state = _RELEASED
        step.refunded = step.hold
        self._record("release", step.step_id, step.hold)
        return step.hold

    # ------------------------------------------------------------------ queries
    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def released_total(self) -> Decimal:
        """Total refunded remainders plus cancelled holds."""
        return self._released

    def step_state(self, step_id: object) -> str:
        """Return ``reserved``, ``settled`` or ``released`` for a known step."""
        return self._get(step_id).state

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available balances."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all audit entries in the order they were recorded."""
        return tuple(self._log)

    def reconcile(self) -> BalanceSnapshot:
        """Recompute every balance from per-step records and compare with the totals.

        Returns the snapshot when everything agrees; raises :class:`LedgerError`
        otherwise.
        """
        reserved = ZERO
        settled = ZERO
        released = ZERO
        for step in self._steps.values():
            if step.state == _OPEN:
                reserved += step.hold
            elif step.state == _SETTLED:
                settled += step.charged
                released += step.refunded
            else:
                released += step.refunded
        if (reserved, settled, released) != (self._reserved, self._settled, self._released):
            raise LedgerError("ledger totals do not match per-step records")
        snap = self.snapshot()
        if snap.available < 0:
            raise LedgerError("ledger is over budget")
        return snap

