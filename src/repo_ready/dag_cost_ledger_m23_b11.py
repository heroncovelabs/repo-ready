"""Exact-``Decimal`` cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces one budget cap across the steps of a
workflow.  Each step first places a reservation hold and is later settled with
its actual charge; any unused part of the hold is released back to the budget.

All amounts must be :class:`~decimal.Decimal` instances and are kept in whole
cents.  Step amounts are rounded half-up.  The cap is rounded down, so that
rounding can never raise the budget.  Arithmetic is exact and independent of
the caller's decimal context.

Invariants: ``reserved + settled + available == cap`` and ``available >= 0``.
A refused operation changes neither the balances nor the audit log.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import MAX_EMAX, MAX_PREC, MIN_EMIN, ROUND_DOWN, ROUND_HALF_UP, Context, Decimal

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

# Unbounded precision: additions and subtractions are never rounded.
_EXACT = Context(prec=MAX_PREC, Emax=MAX_EMAX, Emin=MIN_EMIN)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class InvalidAmountError(LedgerError):
    """An amount is negative or not finite."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """A step that already has a reservation was reserved again."""


class UnreservedStepError(LedgerError):
    """A step without an open reservation was settled."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances of a ledger at one point in time, in whole cents.

    ``reserved`` is the total of open holds, ``settled`` the total of actual
    charges and ``available`` what can still be committed.
    """

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as two-place strings in a fixed key order."""
        return {
            "cap": f"{self.cap:f}",
            "reserved": f"{self.reserved:f}",
            "settled": f"{self.settled:f}",
            "available": f"{self.available:f}",
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation.

    ``sequence`` starts at 1 and increases by one per entry.  ``action`` is
    ``"reserve"`` or ``"settle"``.  ``amount`` is the hold placed or the actual
    charge, ``released`` is the unused part of the hold returned by a
    settlement, and ``balance`` is the snapshot taken after the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


class WorkflowCostLedger:
    """Reservation and settlement ledger bounded by ``workflow_cap_usd``."""

    def __init__(self, workflow_cap_usd: Decimal) -> None:
        """Open an empty ledger.

        Raises ``TypeError`` if the cap is not a ``Decimal`` and
        :class:`InvalidAmountError` if it is negative or not finite.
        """
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = ZERO
        self._settled = ZERO
        self._released = ZERO
        self._holds: dict[str, Decimal] = {}
        self._steps: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of the hold remainders released by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """All successful operations, oldest first."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        committed = _EXACT.add(self._reserved, self._settled)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=_EXACT.subtract(self._cap, committed),
        )

    def reserve(self, step_id: str, amount: Decimal) -> AuditEntry:
        """Place a hold of ``amount`` for ``step_id``.

        A step can be reserved only once, even after it has been settled.

        Raises ``TypeError`` for wrongly typed arguments, ``ValueError`` for an
        empty ``step_id``, :class:`InvalidAmountError` for a negative or
        non-finite amount, :class:`DuplicateReservationError` for a repeated
        step and :class:`BudgetExceededError` if the hold exceeds the available
        budget.
        """
        _require_step_id(step_id)
        hold = _to_cents("amount", amount, ROUND_HALF_UP)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if hold > available:
            raise BudgetExceededError(
                f"reserving {hold:f} for step {step_id!r} exceeds available {available:f}"
            )
        self._steps.add(step_id)
        self._holds[step_id] = hold
        self._reserved = _EXACT.add(self._reserved, hold)
        return self._record("reserve", step_id, hold, ZERO)

    def settle(self, step_id: str, actual: Decimal) -> AuditEntry:
        """Charge ``actual`` for ``step_id`` and close its hold.

        A charge below the hold releases the remainder.  A charge above the
        hold is accepted only if the excess fits in the available budget;
        otherwise the hold stays open.

        Raises ``TypeError`` for wrongly typed arguments, ``ValueError`` for an
        empty ``step_id``, :class:`InvalidAmountError` for a negative or
        non-finite charge, :class:`UnreservedStepError` if the step has no open
        hold and :class:`BudgetExceededError` if the excess does not fit.
        """
        _require_step_id(step_id)
        charge = _to_cents("actual", actual, ROUND_HALF_UP)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        available = self.snapshot().available
        if charge > _EXACT.add(hold, available):
            raise BudgetExceededError(
                f"settling {charge:f} for step {step_id!r} exceeds hold {hold:f} "
                f"plus available {available:f}"
            )
        remainder = _EXACT.subtract(hold, charge) if charge < hold else ZERO
        del self._holds[step_id]
        self._reserved = _EXACT.subtract(self._reserved, hold)
        self._settled = _EXACT.add(self._settled, charge)
        self._released = _EXACT.add(self._released, remainder)
        return self._record("settle", step_id, charge, remainder)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._log.append(entry)
        return entry


def _require_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError("step_id must be a str")
    if not step_id:
        raise ValueError("step_id must not be empty")


def _to_cents(name: str, value: object, rounding: str) -> Decimal:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal")
    if not value.is_finite():
        raise InvalidAmountError(f"{name} must be finite")
    if value < 0:
        raise InvalidAmountError(f"{name} must not be negative")
    # copy_abs turns a negative zero into a plain zero.
    return value.copy_abs().quantize(CENT, rounding=rounding, context=_EXACT)
