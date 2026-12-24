"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`DagCostLedger` guards one workflow budget, ``workflow_cap_usd``.
Each step moves through a one-way lifecycle::

    reserve -> settle   (charge the actual cost, release any unused hold)
            -> release  (cancel the hold without a charge)

A step id can be reserved only once, even after it was settled or released.
A charge above its hold is accepted only when the overage fits in the available
balance, so ``reserved + settled`` never exceeds the cap.  A refused operation
raises and leaves both the balances and the audit log unchanged.

Amounts accept ``Decimal``, ``int`` or numeric ``str``; floats are rejected.
Holds and charges are rounded half-up to cents before any budget check.  The
cap is rounded down to cents, so rounding never raises the budget.  Results do
not depend on the caller's decimal context, and audit entries are numbered
rather than timestamped, so equal operations produce equal output.  Only the
Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import (
    ROUND_DOWN,
    ROUND_HALF_UP,
    Context,
    Decimal,
    Inexact,
    InvalidOperation,
)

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
# Amounts hold at most 28 digits; sums get headroom and trap any lost digit.
_AMOUNT_CONTEXT = Context(prec=28, traps=[InvalidOperation])
_SUM_CONTEXT = Context(prec=60, traps=[InvalidOperation, Inexact])


class LedgerError(ValueError):
    """Base class for refused ledger operations and invalid values."""


class OverBudgetError(LedgerError):
    """Raised when an operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """Raised when a step id is reserved more than once."""


class UnreservedStepError(LedgerError):
    """Raised when settling or releasing a step that was never reserved."""


class InvalidTransitionError(LedgerError):
    """Raised when settling or releasing a step that is already closed."""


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
    return cents.copy_abs()  # turns -0.00 into 0.00


def _add(left: Decimal, right: Decimal) -> Decimal:
    return _SUM_CONTEXT.add(left, right)


def _subtract(left: Decimal, right: Decimal) -> Decimal:
    return _SUM_CONTEXT.subtract(left, right)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances, where ``available = cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One applied operation and the balances right after it.

    ``event`` is ``open``, ``reserve``, ``settle`` or ``release``.  ``amount``
    is the cap, the hold, the actual charge or the cancelled hold respectively;
    ``released`` is the part of a hold returned to the available balance.
    ``step_id`` is ``None`` only for ``open``.
    """

    sequence: int
    event: str
    step_id: str | None
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return {
            "sequence": self.sequence,
            "event": self.event,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


@dataclass(frozen=True)
class StepRecord:
    """State of one step; ``status`` is ``reserved``, ``settled`` or ``released``.

    ``held`` is the original hold.  ``overage`` is the part of the settled
    charge above that hold.
    """

    step_id: str
    status: str
    held: Decimal
    settled: Decimal = _ZERO
    released: Decimal = _ZERO
    overage: Decimal = _ZERO

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return {
            "step_id": self.step_id,
            "status": self.status,
            "held": str(self.held),
            "settled": str(self.settled),
            "released": str(self.released),
            "overage": str(self.overage),
        }


@dataclass(frozen=True)
class Reconciliation:
    """Per-step totals compared with the running ledger balances.

    ``steps`` and ``open_steps`` follow reservation order.  ``balanced`` is true
    when totals recomputed from the steps match the ledger balances and
    ``held + overage == reserved + settled + released``.
    """

    balance: BalanceSnapshot
    held: Decimal
    released: Decimal
    overage: Decimal
    steps: tuple[StepRecord, ...]
    open_steps: tuple[str, ...]
    balanced: bool

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return {
            "balance": self.balance.to_dict(),
            "held": str(self.held),
            "released": str(self.released),
            "overage": str(self.overage),
            "steps": [step.to_dict() for step in self.steps],
            "open_steps": list(self.open_steps),
            "balanced": self.balanced,
        }


class DagCostLedger:
    """Budget ledger for one workflow; see the module docstring for the rules."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._steps: dict[str, StepRecord] = {}
        self._audit: list[AuditEntry] = []
        self._record("open", None, self._cap, _ZERO)

    @property
    def workflow_cap_usd(self) -> Decimal:
        """The workflow budget cap."""
        return self._cap

    @property
    def released_usd(self) -> Decimal:
        """Total of all holds, or parts of holds, returned to the budget."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Applied operations, oldest first, numbered from 1."""
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        available = _subtract(_subtract(self._cap, self._reserved), self._settled)
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Hold ``amount_usd`` for ``step_id``."""
        self._check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"step {step_id!r}: reservation {amount} exceeds available {available}"
            )
        self._reserved = _add(self._reserved, amount)
        self._steps[step_id] = StepRecord(step_id, "reserved", amount)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge ``actual_usd`` to ``step_id`` and release the unused hold."""
        step = self._open_step(step_id, "settle")
        actual = _to_cents("actual_usd", actual_usd)
        released = _ZERO
        overage = _ZERO
        if actual > step.held:
            overage = _subtract(actual, step.held)
            available = self.snapshot().available
            if overage > available:
                raise OverBudgetError(
                    f"step {step_id!r}: charge {actual} exceeds hold {step.held}"
                    f" plus available {available}"
                )
        else:
            released = _subtract(step.held, actual)
        self._reserved = _subtract(self._reserved, step.held)
        self._settled = _add(self._settled, actual)
        self._released = _add(self._released, released)
        self._steps[step_id] = StepRecord(
            step_id, "settled", step.held, actual, released, overage
        )
        return self._record("settle", step_id, actual, released)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the hold of ``step_id`` without charging it."""
        step = self._open_step(step_id, "release")
        self._reserved = _subtract(self._reserved, step.held)
        self._released = _add(self._released, step.held)
        self._steps[step_id] = StepRecord(
            step_id, "released", step.held, released=step.held
        )
        return self._record("release", step_id, step.held, step.held)

    def reconcile(self) -> Reconciliation:
        """Recompute totals from the steps and compare them with the balances."""
        held = reserved = settled = released = overage = _ZERO
        open_steps = []
        for step in self._steps.values():
            held = _add(held, step.held)
            settled = _add(settled, step.settled)
            released = _add(released, step.released)
            overage = _add(overage, step.overage)
            if step.status == "reserved":
                reserved = _add(reserved, step.held)
                open_steps.append(step.step_id)
        balanced = (
            (reserved, settled, released)
            == (self._reserved, self._settled, self._released)
            and _add(held, overage) == _add(_add(reserved, settled), released)
        )
        return Reconciliation(
            balance=self.snapshot(),
            held=held,
            released=released,
            overage=overage,
            steps=tuple(self._steps.values()),
            open_steps=tuple(open_steps),
            balanced=balanced,
        )

    @staticmethod
    def _check_step_id(step_id: object) -> None:
        if not isinstance(step_id, str):
            raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
        if not step_id.strip():
            raise LedgerError("step_id must not be empty")

    def _open_step(self, step_id: str, action: str) -> StepRecord:
        self._check_step_id(step_id)
        step = self._steps.get(step_id)
        if step is None:
            raise UnreservedStepError(f"cannot {action} unreserved step {step_id!r}")
        if step.status != "reserved":
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: already {step.status}"
            )
        return step

    def _record(
        self, event: str, step_id: str | None, amount: Decimal, released: Decimal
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
