"""Exact-Decimal cost ledger for a multi-step workflow with a budget cap.

Lifecycle
---------
Every step is reserved once and closed once::

    reserve(step, hold)  ->  settle(step, actual)   charge actual, release the rest
                         ->  release(step)          cancel, release the whole hold

A hold is a ceiling: a settlement may charge less than its hold (the remainder
is released back to the budget) but never more.  Closed steps cannot be
reserved, settled or released again.  These invariants always hold::

    available = cap - reserved - settled
    reserved + settled <= cap
    total held = reserved + settled + released

Amounts
-------
Amounts are ``Decimal``, ``int`` or numeric ``str``; floats are rejected.  Holds
and charges are rounded half-up to cents when they enter the ledger, and the
cap is rounded down so that rounding never raises the budget.  Negative amounts
are rejected before rounding.  Results do not depend on the caller's ambient
decimal context.

A refused operation raises and leaves balances and the audit log unchanged.
Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationReport",
    "StepRecord",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
# Amounts are limited to 28 digits; sums get enough headroom to stay exact.
_AMOUNT_CONTEXT = Context(prec=28, traps=[InvalidOperation])
_SUM_CONTEXT = Context(prec=60, traps=[InvalidOperation])


class LedgerError(ValueError):
    """Invalid ledger input or a refused ledger operation."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the cap or the step's hold allows."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that permits the operation."""


def _to_cents(name: str, value: object, rounding: str = ROUND_HALF_UP) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite")
    if number < 0:
        raise LedgerError(f"{name} must not be negative")
    try:
        cents = number.quantize(_CENTS, rounding=rounding, context=_AMOUNT_CONTEXT)
    except InvalidOperation:
        raise LedgerError(f"{name} is too large") from None
    return cents.copy_abs()  # normalizes negative zero


def _add(left: Decimal, right: Decimal) -> Decimal:
    return _SUM_CONTEXT.add(left, right)


def _subtract(left: Decimal, right: Decimal) -> Decimal:
    return _SUM_CONTEXT.subtract(left, right)


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id.strip():
        raise LedgerError("step_id must not be empty")


def _json_value(value: object) -> object:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, BalanceSnapshot):
        return value.to_dict()
    if isinstance(value, tuple):
        return list(value)
    return value


class _Record:
    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return {item.name: _json_value(getattr(self, item.name)) for item in fields(self)}


@dataclass(frozen=True)
class BalanceSnapshot(_Record):
    """Workflow balances at one point in time."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class StepRecord(_Record):
    """One step: its original hold and, once closed, how the hold was used.

    ``status`` is ``"reserved"``, ``"settled"`` or ``"released"``.
    """

    step_id: str
    status: str
    held: Decimal
    settled: Decimal = _ZERO
    released: Decimal = _ZERO


@dataclass(frozen=True)
class AuditEntry(_Record):
    """One successful operation and the balances right after it.

    ``action`` is ``"reserve"``, ``"settle"`` or ``"release"``.  ``held`` is the
    step's hold, ``settled`` the charge and ``released`` the amount returned to
    the budget by this operation.  ``sequence`` starts at 1 without gaps.
    """

    sequence: int
    action: str
    step_id: str
    held: Decimal
    settled: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass(frozen=True)
class ReconciliationReport(_Record):
    """Totals recomputed from the audit log and compared with the balances.

    ``held`` is everything ever reserved and ``outstanding`` the part still on
    hold for ``open_steps`` (in reservation order).  ``balanced`` is true when
    the recomputed totals match the ledger's running balances.
    """

    held: Decimal
    settled: Decimal
    released: Decimal
    outstanding: Decimal
    open_steps: tuple[str, ...]
    balanced: bool


class DagCostLedger:
    """Track holds and charges of workflow steps against ``workflow_cap_usd``."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._steps: dict[str, StepRecord] = {}
        self._audit: list[AuditEntry] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        """The budget cap in whole cents."""
        return self._cap

    @property
    def released_total(self) -> Decimal:
        """Sum of all hold amounts returned to the budget."""
        return self._released

    @property
    def steps(self) -> tuple[StepRecord, ...]:
        """All steps in reservation order."""
        return tuple(self._steps.values())

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """All successful operations in the order they were applied."""
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=_subtract(_subtract(self._cap, self._reserved), self._settled),
        )

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold for a new step.

        Raises :class:`InvalidTransitionError` if the step was ever reserved
        before and :class:`OverBudgetError` if the hold exceeds the available
        budget.
        """
        _check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        existing = self._steps.get(step_id)
        if existing is not None:
            raise InvalidTransitionError(
                f"step {step_id!r} already has a reservation (status: {existing.status})"
            )
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"cannot reserve {amount} for step {step_id!r}: only {available} available"
            )
        self._reserved = _add(self._reserved, amount)
        self._steps[step_id] = StepRecord(step_id, "reserved", amount)
        return self._record("reserve", self._steps[step_id])

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge the actual cost of a reserved step and release the remainder.

        Raises :class:`InvalidTransitionError` if the step has no open
        reservation and :class:`OverBudgetError` if the charge exceeds the hold.
        """
        _check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        step = self._open_step(step_id, "settle")
        if actual > step.held:
            raise OverBudgetError(
                f"cannot settle {actual} for step {step_id!r}: hold is {step.held}"
            )
        return self._close(step, "settle", "settled", actual)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel a reserved step and return its whole hold to the budget.

        Raises :class:`InvalidTransitionError` if the step has no open
        reservation.
        """
        _check_step_id(step_id)
        return self._close(self._open_step(step_id, "release"), "release", "released", _ZERO)

    def reconcile(self) -> ReconciliationReport:
        """Recompute totals from the audit log and check them against balances."""
        held = settled = released = _ZERO
        open_steps: dict[str, Decimal] = {}
        for entry in self._audit:
            if entry.action == "reserve":
                held = _add(held, entry.held)
                open_steps[entry.step_id] = entry.held
            else:
                settled = _add(settled, entry.settled)
                released = _add(released, entry.released)
                del open_steps[entry.step_id]
        outstanding = _ZERO
        for amount in open_steps.values():
            outstanding = _add(outstanding, amount)
        balanced = (
            (outstanding, settled, released) == (self._reserved, self._settled, self._released)
            and held == _add(_add(outstanding, settled), released)
            and _add(outstanding, settled) <= self._cap
        )
        return ReconciliationReport(
            held=held,
            settled=settled,
            released=released,
            outstanding=outstanding,
            open_steps=tuple(open_steps),
            balanced=balanced,
        )

    def _open_step(self, step_id: str, action: str) -> StepRecord:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} step {step_id!r}: not reserved")
        if step.status != "reserved":
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: already {step.status}"
            )
        return step

    def _close(self, step: StepRecord, action: str, status: str, actual: Decimal) -> AuditEntry:
        remainder = _subtract(step.held, actual)
        self._reserved = _subtract(self._reserved, step.held)
        self._settled = _add(self._settled, actual)
        self._released = _add(self._released, remainder)
        closed = StepRecord(step.step_id, status, step.held, actual, remainder)
        self._steps[step.step_id] = closed
        return self._record(action, closed)

    def _record(self, action: str, step: StepRecord) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._audit) + 1,
            action=action,
            step_id=step.step_id,
            held=step.held,
            settled=step.settled,
            released=step.released,
            balance=self.snapshot(),
        )
        self._audit.append(entry)
        return entry
