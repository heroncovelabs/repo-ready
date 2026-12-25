"""Exact-Decimal cost ledger for multi-step (DAG) workflows.

Lifecycle
---------
Every step is reserved at most once and then closed exactly once::

    reserve(step, amount)  -> "reserved"  hold ``amount`` against the cap
    settle(step, actual)   -> "settled"   charge ``actual``, release the rest
    release(step)          -> "released"  cancel the step, release the full hold

A charge may not exceed its hold, so ``reserved + settled`` never exceeds
``workflow_cap_usd``.  Closed steps are final and cannot be reserved again.

Amounts
-------
Amounts are ``Decimal``, ``int`` or numeric ``str``; floats are rejected.
Signs are checked before rounding, then amounts are rounded half-up to cents.
The cap is rounded *down* to cents so rounding can never raise the budget.
Results do not depend on the caller's ambient decimal context.

A refused operation raises and leaves balances and the audit log unchanged.
The audit log holds no timestamps, so equal operations give equal output.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "DuplicateReservationError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "Reconciliation",
    "StepRecord",
    "UnreservedStepError",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
# Amounts are limited to 28 digits; sums get ample headroom so they stay exact.
_AMOUNT_CONTEXT = Context(prec=28, traps=[InvalidOperation])
_SUM_CONTEXT = Context(prec=60, traps=[InvalidOperation])


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class OverBudgetError(LedgerError):
    """A hold would exceed the available budget, or a charge its hold."""


class DuplicateReservationError(LedgerError):
    """The step has already been reserved, whatever its current state."""


class UnreservedStepError(LedgerError):
    """The step has never been reserved."""


class InvalidTransitionError(LedgerError):
    """The step is already settled or released."""


def _to_cents(name: str, value: object, rounding: str = ROUND_HALF_UP) -> Decimal:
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
    try:
        cents = number.quantize(_CENTS, rounding=rounding, context=_AMOUNT_CONTEXT)
    except InvalidOperation:
        raise ValueError(f"{name} is too large") from None
    return cents.copy_abs()  # turns "-0" into plain zero


def _add(left: Decimal, right: Decimal) -> Decimal:
    return _SUM_CONTEXT.add(left, right)


def _subtract(left: Decimal, right: Decimal) -> Decimal:
    return _SUM_CONTEXT.subtract(left, right)


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id.strip():
        raise ValueError("step_id must not be empty")


def _to_dict(record: object) -> dict:
    result = {}
    for item in fields(record):
        value = getattr(record, item.name)
        if isinstance(value, Decimal):
            value = str(value)
        elif isinstance(value, BalanceSnapshot):
            value = value.to_dict()
        result[item.name] = value
    return result


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one moment; ``available == cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _to_dict(self)


@dataclass(frozen=True)
class StepRecord:
    """State of one step; ``held`` is the amount originally reserved."""

    step_id: str
    status: str
    held: Decimal
    settled: Decimal = _ZERO
    released: Decimal = _ZERO

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _to_dict(self)


@dataclass(frozen=True)
class AuditEntry:
    """One accepted operation and the balances right after it.

    ``action`` is ``"reserve"``, ``"settle"`` or ``"release"``.  ``amount`` is
    the hold placed, the charge settled or the hold cancelled respectively;
    ``released`` is what the operation returned to the available budget.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _to_dict(self)


@dataclass(frozen=True)
class Reconciliation:
    """Audit-log totals compared with the ledger's current balances.

    ``balanced`` is true when the log replays to the current balances and
    ``held == outstanding + settled + released``.
    """

    held: Decimal
    outstanding: Decimal
    settled: Decimal
    released: Decimal
    open_steps: tuple[str, ...]
    balanced: bool


class DagCostLedger:
    """Track holds and charges of one workflow against ``workflow_cap_usd``."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._steps: dict[str, StepRecord] = {}
        self._audit: list[AuditEntry] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        """The budget cap, rounded down to cents."""
        return self._cap

    @property
    def released(self) -> Decimal:
        """Total returned to the budget by settlements and releases."""
        return self._released

    @property
    def steps(self) -> tuple[StepRecord, ...]:
        """All step records in reservation order."""
        return tuple(self._steps.values())

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """All accepted operations in order, with ``sequence`` from 1."""
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        committed = _add(self._reserved, self._settled)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=_subtract(self._cap, committed),
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> StepRecord:
        """Hold ``amount`` for ``step_id``.

        Raises ``DuplicateReservationError`` if the step was ever reserved and
        ``OverBudgetError`` if ``amount`` exceeds the available budget.
        """
        _check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(
                f"cannot reserve {hold} for step {step_id!r}: only {available} available"
            )
        self._reserved = _add(self._reserved, hold)
        return self._record("reserve", StepRecord(step_id, "reserved", hold), hold)

    def settle(self, step_id: str, actual: Decimal | int | str) -> StepRecord:
        """Charge ``actual`` for ``step_id`` and release the rest of its hold.

        Raises ``UnreservedStepError`` for an unknown step,
        ``InvalidTransitionError`` for a closed one and ``OverBudgetError`` if
        ``actual`` exceeds the hold.
        """
        _check_step_id(step_id)
        charge = _to_cents("actual", actual)
        held = self._open_step(step_id, "settle").held
        if charge > held:
            raise OverBudgetError(
                f"cannot settle {charge} for step {step_id!r}: only {held} reserved"
            )
        return self._close("settle", StepRecord(
            step_id, "settled", held, settled=charge, released=_subtract(held, charge)
        ), charge)

    def release(self, step_id: str) -> StepRecord:
        """Cancel ``step_id`` without a charge and release its full hold.

        Raises ``UnreservedStepError`` for an unknown step and
        ``InvalidTransitionError`` for a closed one.
        """
        _check_step_id(step_id)
        held = self._open_step(step_id, "release").held
        return self._close(
            "release", StepRecord(step_id, "released", held, released=held), held
        )

    def reconcile(self) -> Reconciliation:
        """Replay the audit log and compare it with the current balances."""
        held = settled = released = _ZERO
        for entry in self._audit:
            if entry.action == "reserve":
                held = _add(held, entry.amount)
            elif entry.action == "settle":
                settled = _add(settled, entry.amount)
            released = _add(released, entry.released)
        open_records = [step for step in self.steps if step.status == "reserved"]
        outstanding = _ZERO
        for step in open_records:
            outstanding = _add(outstanding, step.held)
        balanced = (
            held == _add(_add(outstanding, settled), released)
            and (outstanding, settled, released)
            == (self._reserved, self._settled, self._released)
        )
        return Reconciliation(
            held=held,
            outstanding=outstanding,
            settled=settled,
            released=released,
            open_steps=tuple(step.step_id for step in open_records),
            balanced=balanced,
        )

    def _open_step(self, step_id: str, action: str) -> StepRecord:
        step = self._steps.get(step_id)
        if step is None:
            raise UnreservedStepError(f"cannot {action} step {step_id!r}: not reserved")
        if step.status != "reserved":
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: already {step.status}"
            )
        return step

    def _close(self, action: str, step: StepRecord, amount: Decimal) -> StepRecord:
        self._reserved = _subtract(self._reserved, step.held)
        self._settled = _add(self._settled, step.settled)
        self._released = _add(self._released, step.released)
        return self._record(action, step, amount)

    def _record(self, action: str, step: StepRecord, amount: Decimal) -> StepRecord:
        self._steps[step.step_id] = step
        self._audit.append(AuditEntry(
            sequence=len(self._audit) + 1,
            action=action,
            step_id=step.step_id,
            amount=amount,
            released=step.released,
            balance=self.snapshot(),
        ))
        return step
