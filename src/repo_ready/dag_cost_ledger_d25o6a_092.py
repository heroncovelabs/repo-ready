"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` holds a workflow budget cap and tracks, per step:

- a reservation hold taken before the step runs (:meth:`reserve`);
- the actual settled charge once the step finishes (:meth:`settle`), which
  releases any remainder of the hold back to the budget (a partial refund).

All money is :class:`decimal.Decimal` rounded half-up to whole cents. Floats
are rejected because they cannot represent cent amounts exactly.

Balances:

- ``reserved``: sum of holds that are still open (not yet settled);
- ``settled``: sum of actual charges;
- ``released``: sum of hold remainders returned by settlement;
- ``available``: ``cap - reserved - settled``.

Every mutation appends an :class:`AuditEntry`; the log is ordered by ``seq``.
:meth:`reconcile` checks that the balances add up to the cap.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateStepError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")

RESERVED = "reserved"
SETTLED = "settled"

_MONEY_TYPES = (Decimal, int, str)


class LedgerError(ValueError):
    """Base class for all ledger errors."""


class OverBudgetError(LedgerError):
    """A reservation or settlement would exceed the budget or the hold."""


class DuplicateStepError(LedgerError):
    """A step already has a reservation in this ledger."""


class InvalidTransitionError(LedgerError):
    """An operation is not allowed for the step's current state."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances of a ledger at one point in time, all cent-exact Decimals."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return the balances as fixed two-decimal strings, in field order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ledger mutation; ``seq`` numbers entries from 1 in order."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    balance_available: Decimal


@dataclass
class _Step:
    hold: Decimal
    state: str = RESERVED
    charge: Decimal = Decimal("0.00")


def _to_cents(value: object, field: str) -> Decimal:
    """Convert ``value`` to a non-negative cent-rounded Decimal."""
    if isinstance(value, bool) or not isinstance(value, _MONEY_TYPES):
        raise TypeError(f"{field} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} is not a valid amount: {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"step_id must be a non-empty string, got {value!r}")
    return value.strip()


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds and settlements."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._log: list[AuditEntry] = []
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")

    @property
    def cap(self) -> Decimal:
        return self._cap

    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self.available(),
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all audit entries in the order they were recorded."""
        return tuple(self._log)

    def step_state(self, step_id: str) -> str | None:
        """Return ``"reserved"``, ``"settled"`` or ``None`` for an unknown step."""
        step = self._steps.get(_step_id(step_id))
        return None if step is None else step.state

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Hold ``amount`` for ``step_id``; return the cent-rounded hold.

        Raises :class:`DuplicateStepError` if the step was already reserved and
        :class:`OverBudgetError` if the hold exceeds the available budget.
        """
        sid = _step_id(step_id)
        hold = _to_cents(amount, "amount")
        if sid in self._steps:
            raise DuplicateStepError(f"step {sid!r} already has a reservation")
        if hold > self.available():
            raise OverBudgetError(
                f"reserving {hold} for {sid!r} exceeds available {self.available()}"
            )
        self._steps[sid] = _Step(hold=hold)
        self._reserved += hold
        self._record("reserve", sid, hold)
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the hold of ``step_id``.

        The remainder of the hold (``hold - actual``) is released back to the
        budget. Returns the released remainder. Raises
        :class:`InvalidTransitionError` if the step is unknown or not open, and
        :class:`OverBudgetError` if ``actual`` exceeds the hold.
        """
        sid = _step_id(step_id)
        charge = _to_cents(actual, "actual")
        step = self._steps.get(sid)
        if step is None:
            raise InvalidTransitionError(f"cannot settle unreserved step {sid!r}")
        if step.state != RESERVED:
            raise InvalidTransitionError(f"step {sid!r} is already {step.state}")
        if charge > step.hold:
            raise OverBudgetError(f"actual {charge} exceeds hold {step.hold} for {sid!r}")
        remainder = step.hold - charge
        step.state = SETTLED
        step.charge = charge
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        self._record("settle", sid, charge)
        if remainder:
            self._record("release", sid, remainder)
        return remainder

    def reconcile(self) -> BalanceSnapshot:
        """Check that cap equals reserved + settled + available and return the snapshot.

        Raises :class:`LedgerError` if the balances do not add up.
        """
        snap = self.snapshot()
        open_holds = sum((s.hold for s in self._steps.values() if s.state == RESERVED), Decimal("0.00"))
        charges = sum((s.charge for s in self._steps.values() if s.state == SETTLED), Decimal("0.00"))
        if open_holds != snap.reserved or charges != snap.settled:
            raise LedgerError("ledger totals disagree with per-step records")
        if snap.cap != snap.reserved + snap.settled + snap.available:
            raise LedgerError("cap does not equal reserved + settled + available")
        return snap

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance_available=self.available(),
            )
        )


def replay(cap: object, operations: Iterable[tuple[str, str, object]]) -> WorkflowCostLedger:
    """Build a ledger by applying ``(action, step_id, amount)`` operations in order.

    ``action`` is ``"reserve"`` or ``"settle"``. Unknown actions raise
    :class:`ValueError`.
    """
    ledger = WorkflowCostLedger(cap)
    for action, step_id, amount in operations:
        if action == "reserve":
            ledger.reserve(step_id, amount)
        elif action == "settle":
            ledger.settle(step_id, amount)
        else:
            raise ValueError(f"unknown ledger action: {action!r}")
    return ledger
