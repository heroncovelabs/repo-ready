"""Track the cost of a multi-step workflow against a hard budget cap.

Lifecycle
---------
Each step is reserved once and then closed once::

    reserve(step, hold)   -> "reserved"  hold is taken from the available budget
    settle(step, actual)  -> "settled"   actual is charged, hold - actual is released
    release(step)         -> "released"  the whole hold is released, nothing charged

A step ID is never reusable, even after it is closed.  A charge may not exceed
its hold, so ``reserved + settled`` can never pass ``workflow_cap_usd``.  A
refused operation raises and leaves balances and the audit log unchanged.

Arithmetic
----------
Amounts are :class:`decimal.Decimal`; floats are rejected.  Holds and charges
are rounded half-up to cents when they enter the ledger.  The cap is rounded
down to cents so it is never raised above the configured value.  All later
arithmetic is exact and independent of the caller's decimal context.  Audit
entries are numbered from 1 and carry no timestamps, so equal operation
sequences produce equal output.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "InvalidTransitionError",
    "LedgerError",
    "Reconciliation",
    "StepRecord",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
# Amounts are limited to 28 digits; sums get enough headroom to stay exact.
_AMOUNT_CONTEXT = Context(prec=28, traps=[InvalidOperation])
_SUM_CONTEXT = Context(prec=60, traps=[InvalidOperation])


class LedgerError(ValueError):
    """Base class for operations refused by the ledger."""


class BudgetExceededError(LedgerError):
    """A hold exceeds the available budget or a charge exceeds its hold."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that allows the operation."""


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
    return cents.copy_abs()  # Turns "-0" into plain zero.


def _add(left: Decimal, right: Decimal) -> Decimal:
    return _SUM_CONTEXT.add(left, right)


def _subtract(left: Decimal, right: Decimal) -> Decimal:
    return _SUM_CONTEXT.subtract(left, right)


def _total(amounts: list[Decimal]) -> Decimal:
    total = _ZERO
    for amount in amounts:
        total = _add(total, amount)
    return total


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id.strip():
        raise ValueError("step_id must not be empty")


class _Record:
    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        result = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, _Record):
                value = value.to_dict()
            elif isinstance(value, Decimal):
                value = str(value)
            elif isinstance(value, tuple):
                value = list(value)
            result[item.name] = value
        return result


@dataclass(frozen=True)
class BalanceSnapshot(_Record):
    """Ledger balances; ``available`` is ``cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class StepRecord(_Record):
    """One step: its original hold and how that hold was used."""

    step_id: str
    status: str
    hold: Decimal
    settled: Decimal = _ZERO
    released: Decimal = _ZERO


@dataclass(frozen=True)
class AuditEntry(_Record):
    """One accepted operation and the balances right after it.

    ``reserved``, ``settled`` and ``released`` are the amounts held, charged
    and returned to the budget by this operation.
    """

    sequence: int
    action: str
    step_id: str
    reserved: Decimal
    settled: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass(frozen=True)
class Reconciliation(_Record):
    """Running balances compared with totals recomputed from step records.

    ``balanced`` is true when both agree, every hold is fully accounted for
    and the cap is respected.  ``open_steps`` lists steps still holding budget
    in reservation order.
    """

    balance: BalanceSnapshot
    total_held: Decimal
    total_released: Decimal
    open_steps: tuple[str, ...]
    balanced: bool


class WorkflowCostLedger:
    """Budget ledger for one workflow run.

    Raises ``TypeError`` for unsupported amount or step ID types,
    ``ValueError`` for negative, non-finite or malformed amounts, and
    :class:`LedgerError` subclasses for refused operations.
    """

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
    def released(self) -> Decimal:
        """Total returned to the budget by settlements and releases."""
        return self._released

    @property
    def steps(self) -> tuple[StepRecord, ...]:
        """Step records in reservation order."""
        return tuple(self._steps.values())

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Accepted operations in the order they were applied."""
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
        """Hold ``amount`` for a new step."""
        _check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise InvalidTransitionError(
                f"step {step_id!r} already has a reservation "
                f"(status: {self._steps[step_id].status})"
            )
        available = self.snapshot().available
        if hold > available:
            raise BudgetExceededError(
                f"cannot reserve {hold} for step {step_id!r}: only {available} available"
            )
        self._reserved = _add(self._reserved, hold)
        record = StepRecord(step_id, "reserved", hold)
        self._record("reserve", record, reserved=hold)
        return record

    def settle(self, step_id: str, actual: Decimal | int | str) -> StepRecord:
        """Charge ``actual`` for a reserved step and release the remainder."""
        hold = self._open_hold("settle", step_id)
        charge = _to_cents("actual", actual)
        if charge > hold:
            raise BudgetExceededError(
                f"cannot settle {charge} for step {step_id!r}: only {hold} reserved"
            )
        return self._close("settle", "settled", step_id, hold, charge)

    def release(self, step_id: str) -> StepRecord:
        """Cancel a reserved step and release its whole hold."""
        hold = self._open_hold("release", step_id)
        return self._close("release", "released", step_id, hold, _ZERO)

    def reconcile(self) -> Reconciliation:
        """Check the running balances against the individual step records."""
        steps = self.steps
        open_steps = [step for step in steps if step.status == "reserved"]
        balance = self.snapshot()
        held = _total([step.hold for step in steps])
        reserved = _total([step.hold for step in open_steps])
        settled = _total([step.settled for step in steps])
        released = _total([step.released for step in steps])
        balanced = (
            (reserved, settled, released) == (self._reserved, self._settled, self._released)
            and held == _total([reserved, settled, released])
            and balance.available >= 0
        )
        return Reconciliation(
            balance=balance,
            total_held=held,
            total_released=released,
            open_steps=tuple(step.step_id for step in open_steps),
            balanced=balanced,
        )

    def _open_hold(self, action: str, step_id: str) -> Decimal:
        _check_step_id(step_id)
        record = self._steps.get(step_id)
        if record is None:
            raise InvalidTransitionError(f"cannot {action} step {step_id!r}: not reserved")
        if record.status != "reserved":
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: already {record.status}"
            )
        return record.hold

    def _close(
        self, action: str, status: str, step_id: str, hold: Decimal, charge: Decimal
    ) -> StepRecord:
        remainder = _subtract(hold, charge)
        self._reserved = _subtract(self._reserved, hold)
        self._settled = _add(self._settled, charge)
        self._released = _add(self._released, remainder)
        record = StepRecord(step_id, status, hold, charge, remainder)
        self._record(action, record)
        return record

    def _record(self, action: str, record: StepRecord, reserved: Decimal = _ZERO) -> None:
        self._steps[record.step_id] = record
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=record.step_id,
                reserved=reserved,
                settled=record.settled,
                released=record.released,
                balance=self.snapshot(),
            )
        )
