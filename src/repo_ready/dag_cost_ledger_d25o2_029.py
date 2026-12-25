"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Each step first places a reservation hold, then is
either settled with its actual charge (the unused remainder of the hold is
released) or released outright.  Step states move strictly
``reserved -> settled`` or ``reserved -> released``.

Invariant::

    reserved + settled + available == cap

All amounts are :class:`decimal.Decimal`; floats are rejected.  Inputs are
rounded half-up to whole cents.  Every mutation appends an ordered
:class:`AuditEntry`, and :meth:`WorkflowCostLedger.snapshot` returns a
deterministic :class:`BalanceSnapshot`.  Only the Python standard library is
used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would violate ledger rules."""


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise LedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._closed: dict[str, str] = {}
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of hold remainders returned to the budget."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            available=self._cap - reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> Decimal:
        """Place a hold for ``step_id``; return the cent-rounded hold."""
        hold = _to_cents("amount", amount)
        if step_id in self._holds or step_id in self._closed:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._record("reserve", step_id, hold, _ZERO)
        return hold

    def settle(self, step_id: str, actual: Decimal | int | str) -> Decimal:
        """Charge ``actual`` against the hold; return the released remainder."""
        charge = _to_cents("actual", actual)
        hold = self._open_hold(step_id, "settle")
        if charge > hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}"
            )
        del self._holds[step_id]
        remainder = hold - charge
        self._settled += charge
        self._released += remainder
        self._closed[step_id] = "settled"
        self._record("settle", step_id, charge, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the hold for ``step_id``; return the released amount."""
        hold = self._open_hold(step_id, "release")
        del self._holds[step_id]
        self._released += hold
        self._closed[step_id] = "released"
        self._record("release", step_id, _ZERO, hold)
        return hold

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        if step_id in self._closed:
            raise LedgerError(
                f"cannot {action} step {step_id!r}: already {self._closed[step_id]}"
            )
        if step_id not in self._holds:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=self.snapshot(),
            )
        )
