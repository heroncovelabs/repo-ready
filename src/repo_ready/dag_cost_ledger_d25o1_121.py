"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` is created with a ``workflow_cap_usd``.  Each step
first places a hold with ``reserve`` and is later reconciled with ``settle``,
which charges the actual cost and releases any unused remainder of the hold.
At all times ``settled + reserved <= cap``.

A step can be reserved once and settled once.  A settlement may exceed its hold
only if the excess fits in the available balance.  A refused operation leaves
the ledger and its audit log unchanged.

Amounts are ``Decimal``, ``int`` or numeric ``str`` values (floats are
rejected) and are rounded half-up to whole cents before they are checked or
recorded.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal, InvalidOperation, localcontext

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
_CONTEXT = Context(prec=100, rounding=ROUND_HALF_UP)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class BudgetExceededError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step has already been reserved, whether or not it has settled."""


class UnreservedStepError(LedgerError):
    """The step has no open reservation to settle."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances in USD, each quantized to cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-friendly dict with amounts rendered as strings."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition.

    ``sequence`` starts at 1 and ``action`` is ``"reserve"`` or ``"settle"``.
    ``amount`` is the hold placed or the actual charge, ``released`` is the
    unused part of the hold returned by a settlement, and ``balance`` is the
    snapshot taken after the transition.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with amounts rendered as strings."""
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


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
    try:
        cents = number.quantize(_CENTS, context=_CONTEXT)
    except InvalidOperation:
        raise ValueError(f"{name} is too large") from None
    # copy_abs turns a negative zero into a plain zero.
    return cents.copy_abs()


def _require_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id:
        raise ValueError("step_id must not be empty")


class WorkflowCostLedger:
    """Track holds, charges and released remainders against a workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        """Open a ledger.

        Raises ``TypeError`` for a float or other unsupported type and
        ``ValueError`` for a negative, non-finite or unparseable cap.
        """
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._holds: dict[str, Decimal] = {}
        self._seen: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Total hold remainders released by settlements so far."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful transitions in the order they happened."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(_CONTEXT):
            available = self._cap - self._settled - self._reserved
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold of ``amount_usd`` for ``step_id``.

        Raises ``DuplicateReservationError`` if the step was reserved before,
        ``BudgetExceededError`` if the hold exceeds the available balance, and
        ``TypeError``/``ValueError`` for an invalid step ID or amount.
        """
        _require_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._seen:
            raise DuplicateReservationError(f"step already reserved: {step_id!r}")
        available = self.snapshot().available
        if amount > available:
            raise BudgetExceededError(
                f"cannot reserve {amount} for {step_id!r}: only {available} available"
            )
        with localcontext(_CONTEXT):
            self._reserved += amount
        self._holds[step_id] = amount
        self._seen.add(step_id)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge ``actual_usd`` to ``step_id`` and close its hold.

        Raises ``UnreservedStepError`` if the step has no open hold,
        ``BudgetExceededError`` if the charge exceeds the hold plus the
        available balance (the hold stays open), and ``TypeError``/``ValueError``
        for an invalid step ID or amount.
        """
        _require_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step has no open reservation: {step_id!r}")
        hold = self._holds[step_id]
        with localcontext(_CONTEXT):
            limit = self.snapshot().available + hold
            if actual > limit:
                raise BudgetExceededError(
                    f"cannot settle {actual} for {step_id!r}: only {limit} available"
                )
            released = max(hold - actual, _ZERO)
            self._reserved -= hold
            self._settled += actual
            self._released += released
        del self._holds[step_id]
        return self._record("settle", step_id, actual, released)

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
