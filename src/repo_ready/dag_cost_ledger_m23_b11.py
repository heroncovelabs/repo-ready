"""Exact-Decimal cost ledger for a multi-step (DAG) workflow.

A :class:`WorkflowCostLedger` is opened with a budget cap.  Each step first
places a reservation hold and is later settled with its actual charge; any
unused part of the hold is released back to the available balance::

    available = cap - reserved - settled

``reserved`` counts only outstanding holds, so ``reserved + settled`` never
exceeds ``cap``.  A step may be reserved once and settled once.  A charge
larger than its hold is accepted only if the excess fits in ``available``.

Amounts accept :class:`decimal.Decimal`, ``int`` or numeric ``str`` values;
floats are rejected.  Step amounts are rounded half-up to cents.  The cap is
rounded down to cents so that rounding can never raise the budget.  Refused
operations leave the balances and the audit log unchanged.  Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation, localcontext

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateReservationError",
    "LedgerError",
    "OverBudgetError",
    "UnreservedStepError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
# Independent of the caller's decimal context, so sums and differences stay exact.
_CONTEXT = Context(prec=100)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step has already been reserved."""


class UnreservedStepError(LedgerError):
    """The step has no outstanding reservation to settle."""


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
        with localcontext(_CONTEXT):
            # copy_abs turns "-0" into "0" so it never renders with a sign.
            return number.copy_abs().quantize(_CENTS, rounding=rounding)
    except InvalidOperation:
        raise ValueError(f"{name} is too large to hold to the cent") from None


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id:
        raise ValueError("step_id must not be empty")


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances of a ledger at one point in time, all in whole cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return the balances as two-decimal strings in a fixed key order."""
        return {
            "cap": f"{self.cap:f}",
            "reserved": f"{self.reserved:f}",
            "settled": f"{self.settled:f}",
            "available": f"{self.available:f}",
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation.

    ``sequence`` starts at 1.  ``action`` is ``"reserve"`` or ``"settle"``,
    ``amount`` is the hold placed or the actual charge, ``released`` is the
    unused hold returned by a settlement, and ``balance`` is the state after
    the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable form of the entry."""
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": f"{self.amount:f}",
            "released": f"{self.released:f}",
            "balance": self.balance.to_dict(),
        }


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap.

    Raises ``TypeError`` for unsupported input types and ``ValueError`` for
    negative, non-finite or unparsable amounts and empty step ids.
    """

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._holds: dict[str, Decimal] = {}
        self._steps: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of unused holds released by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful operations, oldest first."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(_CONTEXT):
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``.

        Raises :class:`DuplicateReservationError` if the step was ever reserved
        and :class:`OverBudgetError` if the hold exceeds the available balance.
        """
        _check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"cannot reserve {amount:f} for step {step_id!r}: only {available:f} available"
            )
        with localcontext(_CONTEXT):
            self._reserved += amount
        self._holds[step_id] = amount
        self._steps.add(step_id)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge the actual cost of a reserved step and release its hold.

        Raises :class:`UnreservedStepError` if the step has no outstanding hold
        and :class:`OverBudgetError` if the charge exceeds the hold plus the
        available balance; the hold then stays in place.
        """
        _check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        if step_id not in self._holds:
            reason = "was already settled" if step_id in self._steps else "was never reserved"
            raise UnreservedStepError(f"cannot settle step {step_id!r}: it {reason}")
        held = self._holds[step_id]
        with localcontext(_CONTEXT):
            limit = held + self.snapshot().available
            if actual > limit:
                raise OverBudgetError(
                    f"cannot settle {actual:f} for step {step_id!r}: only {limit:f} coverable"
                )
            released = max(held - actual, _ZERO)
            self._reserved -= held
            self._settled += actual
            self._released += released
        del self._holds[step_id]
        return self._record("settle", step_id, actual, released)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            len(self._log) + 1, action, step_id, amount, released, self.snapshot()
        )
        self._log.append(entry)
        return entry
