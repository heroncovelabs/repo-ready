"""Exact-Decimal cost ledger for a multi-step workflow.

Each step first places a reservation hold against the workflow budget and is
later settled with its actual charge::

    available = cap - reserved - settled

``reserved`` is the sum of the outstanding holds and ``settled`` the sum of the
actual charges.  Settling removes the step's hold, and any unused part of it is
released back to ``available``.  A charge above the hold is accepted only if the
excess fits in ``available``, so ``reserved + settled`` never exceeds the cap.

Amounts are ``Decimal``, ``int`` or numeric ``str`` values; floats are
rejected.  Every amount, including the cap, is rounded half-up to cents when it
enters the ledger.  Refused operations change neither the balances nor the
audit log.  Only the Python standard library is used.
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
    """Base class for refused ledger transitions."""


class BudgetExceededError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step has already been reserved."""


class UnreservedStepError(LedgerError):
    """The step has no outstanding reservation to settle."""


def _exact():
    """Return a decimal context in which sums of cents are never rounded."""
    return localcontext(Context(prec=MAX_PREC))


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
    with _exact():
        # copy_abs turns a negative zero into a plain zero.
        return number.quantize(_CENTS, rounding=ROUND_HALF_UP).copy_abs()


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id:
        raise ValueError("step_id must not be empty")


def _as_dict(record: BalanceSnapshot | AuditEntry) -> dict:
    result = {}
    for item in fields(record):
        value = getattr(record, item.name)
        result[item.name] = str(value) if isinstance(value, Decimal) else value
    return result


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances of a ledger at one point in time."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _as_dict(self)


@dataclass(frozen=True)
class AuditEntry:
    """One successful transition and the balances that resulted from it.

    ``amount`` is the hold for a ``"reserve"`` entry and the actual charge for
    a ``"settle"`` entry.  ``released`` is the unused part of the hold returned
    by this transition.  ``sequence`` starts at 1.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _as_dict(self)


class WorkflowCostLedger:
    """Track holds, charges and releases against one workflow budget cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._steps: set[str] = set()
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total unused hold amounts released by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful transitions in the order they happened."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with _exact():
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``; each step can be reserved only once.

        Raises ``DuplicateReservationError`` if the step was reserved before
        (even if since settled) and ``BudgetExceededError`` if the hold is
        larger than the available balance.
        """
        _check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise BudgetExceededError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        with _exact():
            self._reserved += amount
        self._holds[step_id] = amount
        self._steps.add(step_id)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge the actual cost of ``step_id`` and release the unused hold.

        Raises ``UnreservedStepError`` if the step has no outstanding hold and
        ``BudgetExceededError`` if the charge exceeds the hold by more than the
        available balance; the hold then stays in place.
        """
        _check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no outstanding reservation")
        hold = self._holds[step_id]
        available = self.snapshot().available
        with _exact():
            if actual - hold > available:
                raise BudgetExceededError(
                    f"settling {actual} for step {step_id!r} exceeds "
                    f"hold {hold} plus available {available}"
                )
            released = max(hold - actual, _ZERO)
            self._reserved -= hold
            self._settled += actual
            self._released += released
        del self._holds[step_id]
        return self._record("settle", step_id, actual, released)

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> AuditEntry:
        balances = self.snapshot()
        entry = AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            reserved=balances.reserved,
            settled=balances.settled,
            available=balances.available,
        )
        self._log.append(entry)
        return entry
