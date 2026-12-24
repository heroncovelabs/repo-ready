"""Track the cost of a multi-step workflow with reservation holds.

Lifecycle
---------
Each step is first *reserved* (a hold against the workflow cap) and later
*settled* once with its actual charge.  Settling removes the whole hold,
records the charge and releases any unused remainder back to the budget.
A step id can be reserved only once, even after it has been settled.

The ledger always satisfies::

    available = cap - reserved - settled >= 0

An actual charge may exceed its hold only if the excess fits in ``available``.
A refused operation raises and leaves balances and the audit log unchanged.

Amounts are ``Decimal``, ``int`` or numeric ``str`` values; floats are
rejected.  Each amount is rounded half-up to cents on entry, and all checks
and arithmetic use the rounded value.  Only the Python standard library is
used.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import MAX_PREC, ROUND_HALF_UP, Context, Decimal, InvalidOperation, localcontext

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "DuplicateReservationError",
    "LedgerError",
    "UnreservedStepError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class BudgetExceededError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step already has a reservation, outstanding or settled."""


class UnreservedStepError(LedgerError):
    """The step has no outstanding reservation to settle."""


def _exact_context() -> Context:
    # Independent of the caller's context, so large sums are never rounded.
    return Context(prec=MAX_PREC)


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    with localcontext(_exact_context()):
        try:
            number = Decimal(value)
        except InvalidOperation:
            raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
        if not number.is_finite():
            raise ValueError(f"{name} must be finite")
        if number < 0:
            raise ValueError(f"{name} must not be negative")
        # Adding zero turns a negative zero into a plain zero.
        return number.quantize(_CENTS, rounding=ROUND_HALF_UP) + _ZERO


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")


def _as_dict(record: object) -> dict:
    result = {}
    for item in fields(record):
        value = getattr(record, item.name)
        result[item.name] = str(value) if isinstance(value, Decimal) else value
    return result


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time, in cents-precision ``Decimal``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _as_dict(self)


@dataclass(frozen=True)
class AuditEntry:
    """One successful operation and the balances that resulted from it.

    ``amount`` is the held amount for ``"reserve"`` and the actual charge for
    ``"settle"``.  ``released`` is the unused part of the hold returned by
    this operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _as_dict(self)


class WorkflowCostLedger:
    """In-memory cost ledger for one workflow."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._holds: dict[str, Decimal] = {}
        self._steps: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total unused hold amounts released by settlements."""
        return self._released

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        """Hold ``amount`` for ``step_id`` and return the new balances.

        Raises ``DuplicateReservationError`` if the step was ever reserved and
        ``BudgetExceededError`` if ``amount`` exceeds the available budget.
        """
        _check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if hold > available:
            raise BudgetExceededError(
                f"cannot reserve {hold} for step {step_id!r}: only {available} available"
            )
        with localcontext(_exact_context()):
            self._reserved += hold
        self._holds[step_id] = hold
        self._steps.add(step_id)
        self._record("reserve", step_id, hold, _ZERO)
        return self.snapshot()

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual`` against the hold of ``step_id``.

        Raises ``UnreservedStepError`` if the step has no outstanding hold
        (never reserved or already settled) and ``BudgetExceededError`` if the
        charge exceeds the hold by more than the available budget.
        """
        _check_step_id(step_id)
        charge = _to_cents("actual", actual)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no outstanding reservation")
        hold = self._holds[step_id]
        available = self.snapshot().available
        with localcontext(_exact_context()):
            if charge - hold > available:
                raise BudgetExceededError(
                    f"cannot settle {charge} for step {step_id!r}: "
                    f"hold is {hold} and only {available} more is available"
                )
            released = max(hold - charge, _ZERO)
            self._reserved -= hold
            self._settled += charge
            self._released += released
        del self._holds[step_id]
        self._record("settle", step_id, charge, released)
        return self.snapshot()

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(_exact_context()):
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return successful operations in the order they happened."""
        return tuple(self._log)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        balances = self.snapshot()
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                cap=balances.cap,
                reserved=balances.reserved,
                settled=balances.settled,
                available=balances.available,
            )
        )
