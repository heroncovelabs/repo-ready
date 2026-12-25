"""Exact-Decimal cost ledger for a multi-step workflow.

A step's cost moves through two transitions:

1. :meth:`WorkflowCostLedger.reserve` places a hold against the workflow cap.
2. :meth:`WorkflowCostLedger.settle` replaces the hold with the actual charge
   and releases any unused remainder back to the available balance.

The ledger keeps ``settled + reserved <= cap`` at all times.  A charge larger
than its hold is accepted only if the excess fits in the available balance.
A refused operation raises and changes neither the balances nor the audit log.

Amounts may be :class:`~decimal.Decimal`, ``int`` or numeric ``str``; floats are
rejected.  Step reservations and charges are rounded half-up to cents.  The
workflow cap is rounded down to cents, so rounding never raises the budget.
Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation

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
# A private context keeps results independent of the caller's decimal settings.
_CONTEXT = Context(prec=100)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class BudgetExceededError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step has already been reserved, whether or not it has settled."""


class UnreservedStepError(LedgerError):
    """The step has no open reservation to settle."""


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
        cents = number.quantize(_CENTS, rounding=rounding, context=_CONTEXT)
    except InvalidOperation:
        raise ValueError(f"{name} is too large: {value!r}") from None
    # Adding zero turns a negative zero into a positive one.
    return _CONTEXT.add(cents, _ZERO)


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time.

    ``reserved`` is the total of open holds, ``settled`` the total of actual
    charges and ``available`` equals ``cap - reserved - settled``.
    """

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-friendly dict with amounts as two-decimal strings."""
        return {
            "cap": f"{self.cap:f}",
            "reserved": f"{self.reserved:f}",
            "settled": f"{self.settled:f}",
            "available": f"{self.available:f}",
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful transition.

    ``action`` is ``"reserve"`` or ``"settle"``.  ``reserved_amount`` is the
    step's hold, ``charged_amount`` its actual charge and ``released_amount``
    the unused part of the hold (the last two are zero for a reservation).
    ``balance`` is the snapshot taken after the transition.
    """

    sequence: int
    action: str
    step_id: str
    reserved_amount: Decimal
    charged_amount: Decimal
    released_amount: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict with amounts as two-decimal strings."""
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "reserved_amount": f"{self.reserved_amount:f}",
            "charged_amount": f"{self.charged_amount:f}",
            "released_amount": f"{self.released_amount:f}",
            "balance": self.balance.to_dict(),
        }


class WorkflowCostLedger:
    """Track holds, charges and released remainders under one workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        """Open a ledger.

        Raises ``TypeError`` for a float or other unsupported type and
        ``ValueError`` for a negative, non-finite or unparsable cap.
        """
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._holds: dict[str, Decimal] = {}
        self._seen: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of unused hold remainders released by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful transitions, oldest first."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        committed = _CONTEXT.add(self._reserved, self._settled)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=_CONTEXT.subtract(self._cap, committed),
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> AuditEntry:
        """Hold ``amount`` for ``step_id`` and return the audit entry.

        Raises :class:`DuplicateReservationError` if the step was reserved
        before and :class:`BudgetExceededError` if the hold does not fit in the
        available balance.  Invalid arguments raise ``TypeError`` or
        ``ValueError``.
        """
        _check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._seen:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if hold > available:
            raise BudgetExceededError(
                f"reserving {hold:f} for step {step_id!r} exceeds available {available:f}"
            )
        self._seen.add(step_id)
        self._holds[step_id] = hold
        self._reserved = _CONTEXT.add(self._reserved, hold)
        return self._record("reserve", step_id, hold, _ZERO, _ZERO)

    def settle(self, step_id: str, actual: Decimal | int | str) -> AuditEntry:
        """Charge ``actual`` against the hold for ``step_id``.

        Any unused remainder is released.  Raises :class:`UnreservedStepError`
        if the step has no open hold (never reserved or already settled) and
        :class:`BudgetExceededError` if a charge above the hold does not fit in
        the available balance; the hold then stays open.  Invalid arguments
        raise ``TypeError`` or ``ValueError``.
        """
        _check_step_id(step_id)
        charge = _to_cents("actual", actual)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        limit = _CONTEXT.add(hold, self.snapshot().available)
        if charge > limit:
            raise BudgetExceededError(
                f"settling {charge:f} for step {step_id!r} exceeds limit {limit:f}"
            )
        released = max(_CONTEXT.subtract(hold, charge), _ZERO)
        del self._holds[step_id]
        self._reserved = _CONTEXT.subtract(self._reserved, hold)
        self._settled = _CONTEXT.add(self._settled, charge)
        self._released = _CONTEXT.add(self._released, released)
        return self._record("settle", step_id, hold, charge, released)

    def _record(
        self,
        action: str,
        step_id: str,
        hold: Decimal,
        charge: Decimal,
        released: Decimal,
    ) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            reserved_amount=hold,
            charged_amount=charge,
            released_amount=released,
            balance=self.snapshot(),
        )
        self._log.append(entry)
        return entry
