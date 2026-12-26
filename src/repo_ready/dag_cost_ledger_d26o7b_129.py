"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget capped at
``workflow_cap_usd``.  Each step goes through a small lifecycle::

    reserve(step, hold) -> settle(step, charge)   # charge <= hold: remainder released
                        -> settle(step, charge)   # charge >  hold: excess drawn from free budget
                        -> release(step)          # cancelled: whole hold released

Rules
-----
* All amounts are :class:`decimal.Decimal`, quantized to cents with
  ``ROUND_HALF_UP``.  Floats are rejected; ints and strings are accepted.
* Amounts must be finite and non-negative.
* ``reserved + settled <= cap`` always holds.  ``reserve`` refuses a hold that
  does not fit in the available budget.
* A charge above its hold is accepted only when the free budget covers the
  excess (``charge - hold``); otherwise :class:`OverBudgetError` is raised and
  the ledger is left unchanged.
* Invalid transitions (duplicate reservation, settling or releasing an unknown
  or already-closed step) raise :class:`InvalidTransitionError`.

Reconciliation
--------------
For every step, with ``hold`` the reservation, ``charged`` the settled charge,
``excess`` the part of the charge above the hold, ``released`` the refunded
remainder and ``on_hold`` the open hold, the identity is::

    sum(holds) + sum(excess) == sum(charged) + sum(released) + sum(on_hold)

:meth:`WorkflowCostLedger.reconcile` evaluates both sides from the per-step
records, so it independently checks the ledger's bookkeeping.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationReport",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

_OPEN = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class OverBudgetError(LedgerError):
    """A reservation or excess charge would exceed the workflow cap."""


class InvalidTransitionError(LedgerError):
    """A step operation is not valid in the step's current state."""


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


def _validate_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise ValueError("step_id must be a non-empty string")
    return step_id


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in the ledger's history (all in cents)."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger event."""

    sequence: int
    event: str
    step_id: str
    amount: Decimal
    excess: Decimal
    released: Decimal


@dataclass(frozen=True)
class ReconciliationReport:
    """Result of :meth:`WorkflowCostLedger.reconcile`."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    on_hold: Decimal
    difference: Decimal

    @property
    def balanced(self) -> bool:
        return self.difference == _ZERO


@dataclass
class _Step:
    hold: Decimal
    state: str = _OPEN
    charged: Decimal = _ZERO
    excess: Decimal = _ZERO
    released: Decimal = _ZERO


@dataclass
class WorkflowCostLedger:
    """Budget ledger for a multi-step workflow.

    Construct with the workflow cap, then call :meth:`reserve`, :meth:`settle`
    and :meth:`release` per step.  Every successful call appends an
    :class:`AuditEntry` to :attr:`audit_log`.
    """

    workflow_cap_usd: Decimal
    _steps: dict[str, _Step] = field(default_factory=dict, init=False, repr=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.workflow_cap_usd = _to_cents("workflow_cap_usd", self.workflow_cap_usd)

    # -- state helpers -------------------------------------------------

    def _sum(self, attr: str, state: str | None = None) -> Decimal:
        total = _ZERO
        for step in self._steps.values():
            if state is not None and step.state != state:
                continue
            total += getattr(step, attr)
        return total

    def _reserved_total(self) -> Decimal:
        return self._sum("hold", _OPEN)

    def _settled_total(self) -> Decimal:
        return self._sum("charged")

    def _available(self) -> Decimal:
        return self.workflow_cap_usd - self._reserved_total() - self._settled_total()

    def _record(self, event: str, step_id: str, amount: Decimal,
                excess: Decimal = _ZERO, released: Decimal = _ZERO) -> None:
        self._log.append(AuditEntry(
            sequence=len(self._log) + 1,
            event=event,
            step_id=step_id,
            amount=amount,
            excess=excess,
            released=released,
        ))

    def _get_open(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unknown step {step_id!r}")
        if step.state != _OPEN:
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: already {step.state}"
            )
        return step

    # -- public operations ---------------------------------------------

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold of ``amount`` for ``step_id``; returns the hold."""
        step_id = _validate_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} is already reserved")
        if hold > self._available():
            raise OverBudgetError(
                f"hold {hold} for step {step_id!r} exceeds available budget {self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._record("reserve", step_id, hold)
        return hold

    def settle(self, step_id: str, charge: object) -> Decimal:
        """Settle ``step_id`` with an actual ``charge``.

        A charge at or below the hold releases the remainder.  A charge above
        the hold is accepted only if the free budget covers the excess.
        Returns the amount released (zero when the charge exceeds the hold).
        """
        step_id = _validate_step_id(step_id)
        actual = _to_cents("charge", charge)
        step = self._get_open(step_id, "settle")
        if actual <= step.hold:
            released = step.hold - actual
            excess = _ZERO
        else:
            released = _ZERO
            excess = actual - step.hold
            # The hold is already counted as reserved; only the excess is new.
            if excess > self._available():
                raise OverBudgetError(
                    f"charge {actual} for step {step_id!r} exceeds hold {step.hold} "
                    f"by {excess}, but available budget is {self._available()}"
                )
        step.state = _SETTLED
        step.charged = actual
        step.excess = excess
        step.released = released
        self._record("settle", step_id, actual, excess=excess, released=released)
        return released

    def release(self, step_id: str) -> Decimal:
        """Cancel ``step_id`` without a charge, releasing its whole hold."""
        step_id = _validate_step_id(step_id)
        step = self._get_open(step_id, "release")
        step.state = _RELEASED
        step.released = step.hold
        self._record("release", step_id, step.hold, released=step.hold)
        return step.hold

    def snapshot(self) -> BalanceSnapshot:
        """Current balances: cap, open holds, settled charges, and available."""
        reserved = self._reserved_total()
        settled = self._settled_total()
        return BalanceSnapshot(
            cap=self.workflow_cap_usd,
            reserved=reserved,
            settled=settled,
            available=self.workflow_cap_usd - reserved - settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Ordered, immutable view of all ledger events."""
        return tuple(self._log)

    def reconcile(self) -> ReconciliationReport:
        """Check ``holds + excess == settled + released + on_hold``."""
        holds = self._sum("hold")
        excess = self._sum("excess")
        settled = self._settled_total()
        released = self._sum("released")
        on_hold = self._reserved_total()
        difference = (holds + excess) - (settled + released + on_hold)
        return ReconciliationReport(
            holds=holds,
            excess=excess,
            settled=settled,
            released=released,
            on_hold=on_hold,
            difference=difference,
        )
