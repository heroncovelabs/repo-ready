"""Exact-Decimal cost ledger for multi-step (DAG) workflows.

Lifecycle
---------
Every step is reserved at most once and then closed at most once::

    (unreserved) --reserve--> reserved --settle---> settled
                                       --release--> released

* ``reserve`` places a hold; it is refused when the hold exceeds what is
  still available under ``workflow_cap_usd``.
* ``settle`` records the actual charge and returns the unused remainder of
  the hold to the available balance.  A charge above the hold is refused,
  because the hold is the most the step was authorized to spend.
* ``release`` cancels a hold without charging anything.

Refused operations raise and leave the balances and audit log unchanged.

Money
-----
Amounts are ``Decimal``, ``int`` or numeric ``str``; floats are rejected.
Each amount is rounded half-up to cents once, on entry, and all later
arithmetic is exact.  The cap is rounded down so that rounding never raises
the authorized budget.  Results do not depend on the ambient decimal context,
and no clock is read, so equal operations give equal snapshots and logs.
Only the Python standard library is used.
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
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
_CONTEXT = Context(prec=60, traps=[InvalidOperation])

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for operations refused by the ledger."""


class OverBudgetError(LedgerError):
    """An amount exceeds the available budget or the step's hold."""


class DuplicateReservationError(LedgerError):
    """The step has already been reserved, whatever its current state."""


class InvalidTransitionError(LedgerError):
    """The step is not in the state the operation requires."""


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
        # copy_abs turns a negative zero into a plain zero.
        return number.copy_abs().quantize(_CENTS, rounding=rounding, context=_CONTEXT)
    except InvalidOperation:
        raise ValueError(f"{name} is too large") from None


def _add(left: Decimal, right: Decimal) -> Decimal:
    return _CONTEXT.add(left, right)


def _subtract(left: Decimal, right: Decimal) -> Decimal:
    return _CONTEXT.subtract(left, right)


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id.strip():
        raise ValueError("step_id must not be blank")


def _flat_dict(record: object) -> dict:
    result = {}
    for item in fields(record):
        value = getattr(record, item.name)
        result[item.name] = str(value) if isinstance(value, Decimal) else value
    return result


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one moment; ``cap == reserved + settled + available``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _flat_dict(self)


@dataclass(frozen=True)
class StepRecord:
    """State of one step.

    ``held`` is the original reservation.  Once the step is closed,
    ``held == settled + released``.
    """

    step_id: str
    status: str
    held: Decimal
    settled: Decimal = _ZERO
    released: Decimal = _ZERO

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _flat_dict(self)


@dataclass(frozen=True)
class AuditEntry:
    """One accepted operation.

    ``event`` is ``reserve``, ``settle`` or ``release``.  ``amount`` is the
    hold placed, the actual charge or the hold cancelled, respectively, and
    ``released`` is what the operation returned to the available balance.
    ``balance`` is the snapshot taken after the operation.
    """

    sequence: int
    event: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        result = _flat_dict(self)
        result["balance"] = self.balance.to_dict()
        return result


@dataclass(frozen=True)
class Reconciliation:
    """Totals recomputed from step records and compared with the balances.

    ``open_steps`` lists steps still holding budget, in reservation order.
    ``is_balanced`` is true when the recomputed totals match the running
    balances and every held cent is reserved, settled or released.
    """

    balance: BalanceSnapshot
    total_held: Decimal
    total_released: Decimal
    steps: tuple[StepRecord, ...]
    open_steps: tuple[str, ...]
    is_balanced: bool

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        result = _flat_dict(self)
        result["balance"] = self.balance.to_dict()
        result["steps"] = [step.to_dict() for step in self.steps]
        result["open_steps"] = list(self.open_steps)
        return result


class DagCostLedger:
    """Track holds and charges for one workflow under a fixed budget cap."""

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
        """Total returned to the available balance by settlements and releases."""
        return self._released

    @property
    def steps(self) -> tuple[StepRecord, ...]:
        """All step records in reservation order."""
        return tuple(self._steps.values())

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Accepted operations in order, with sequence numbers from 1."""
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

    def reserve(self, step_id: str, amount: Decimal | int | str) -> AuditEntry:
        """Hold ``amount`` for a step that has never been reserved."""
        _check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(
                f"cannot reserve {hold} for step {step_id!r}: only {available} available"
            )
        self._steps[step_id] = StepRecord(step_id, _RESERVED, hold)
        self._reserved = _add(self._reserved, hold)
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: Decimal | int | str) -> AuditEntry:
        """Charge ``actual`` against the step's hold and release the remainder."""
        _check_step_id(step_id)
        charge = _to_cents("actual", actual)
        held = self._open_hold(step_id, "settle")
        if charge > held:
            raise OverBudgetError(
                f"cannot settle {charge} for step {step_id!r}: only {held} reserved"
            )
        return self._close("settle", step_id, _SETTLED, held, charge)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the step's hold without charging anything."""
        _check_step_id(step_id)
        held = self._open_hold(step_id, "release")
        return self._close("release", step_id, _RELEASED, held, _ZERO)

    def reconcile(self) -> Reconciliation:
        """Recompute totals from the step records and check the balances."""
        held = reserved = settled = released = _ZERO
        open_steps = []
        for step in self._steps.values():
            held = _add(held, step.held)
            settled = _add(settled, step.settled)
            released = _add(released, step.released)
            if step.status == _RESERVED:
                reserved = _add(reserved, step.held)
                open_steps.append(step.step_id)
        accounted = _add(_add(reserved, settled), released)
        return Reconciliation(
            balance=self.snapshot(),
            total_held=held,
            total_released=released,
            steps=self.steps,
            open_steps=tuple(open_steps),
            is_balanced=(
                held == accounted
                and (reserved, settled, released)
                == (self._reserved, self._settled, self._released)
            ),
        )

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} step {step_id!r}: it is not reserved")
        if step.status != _RESERVED:
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: it is already {step.status}"
            )
        return step.held

    def _close(
        self, event: str, step_id: str, status: str, held: Decimal, charge: Decimal
    ) -> AuditEntry:
        remainder = _subtract(held, charge)
        self._steps[step_id] = StepRecord(step_id, status, held, charge, remainder)
        self._reserved = _subtract(self._reserved, held)
        self._settled = _add(self._settled, charge)
        self._released = _add(self._released, remainder)
        amount = charge if status == _SETTLED else held
        return self._record(event, step_id, amount, remainder)

    def _record(
        self, event: str, step_id: str, amount: Decimal, released: Decimal
    ) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._audit) + 1,
            event=event,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._audit.append(entry)
        return entry
