"""Exact-Decimal cost ledger for a multi-step workflow with reservation holds.

Model
-----
A workflow has a budget cap (``workflow_cap_usd``).  Each step first places a
reservation *hold* for an estimated amount.  When the step finishes it is
*settled* with its actual charge, which must not exceed the hold; the unused
part of the hold is *released* back to the available balance.  A hold may also
be released outright without settling.

Invariants::

    reserved  = sum of active holds
    settled   = sum of settled charges
    available = cap - reserved - settled

Committed spend (``reserved + settled``) can never exceed the cap.

All amounts are :class:`decimal.Decimal`, rounded half-up to cents on entry.
Floats are rejected.  Negative amounts are rejected.  Every mutation appends an
ordered :class:`AuditEntry`.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "DuplicateReservationError",
    "InvalidAmountError",
    "LedgerError",
    "OverBudgetError",
    "UnreservedStepError",
]

_CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for all ledger errors."""


class InvalidAmountError(LedgerError):
    """An amount or cap is not a finite, non-negative Decimal-compatible value."""


class DuplicateReservationError(LedgerError):
    """A step already holds (or held) a reservation in this ledger."""


class UnreservedStepError(LedgerError):
    """A settle or release was requested for a step without an active hold."""


class OverBudgetError(LedgerError):
    """An operation would commit more than the cap or charge more than a hold."""


@dataclass(frozen=True)
class BalanceSnapshot:
    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "cap_usd": str(self.cap_usd),
            "reserved_usd": str(self.reserved_usd),
            "settled_usd": str(self.settled_usd),
            "available_usd": str(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount_usd: Decimal
    available_after_usd: Decimal


def _to_cents(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(
            f"{name} must be a Decimal, int or str, not {type(value).__name__}"
        )
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
        if not amount.is_finite():
            raise InvalidAmountError(f"{name} must be finite")
        if amount < 0:
            raise InvalidAmountError(f"{name} must not be negative")
        return amount.quantize(_CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise InvalidAmountError(f"{name} is not a valid decimal: {value!r}") from exc


def _step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError("step_id must be a non-empty string")
    return step_id


class DagCostLedger:
    """Track a workflow budget with per-step holds, settlements and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._seen: set[str] = set()
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def cap_usd(self) -> Decimal:
        return self._cap

    @property
    def reserved_usd(self) -> Decimal:
        return sum(self._holds.values(), _ZERO).quantize(_CENT)

    @property
    def settled_usd(self) -> Decimal:
        return self._settled

    @property
    def released_usd(self) -> Decimal:
        return self._released

    @property
    def available_usd(self) -> Decimal:
        return self._cap - self.reserved_usd - self._settled

    @property
    def holds(self) -> dict[str, Decimal]:
        """Active holds keyed by step id, sorted by step id."""
        return dict(sorted(self._holds.items()))

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=self.reserved_usd,
            settled_usd=self._settled,
            available_usd=self.available_usd,
        )

    def reserve(self, step_id: str, amount_usd: object) -> Decimal:
        """Place a hold for ``step_id``.  Returns the rounded hold amount."""
        sid = _step_id(step_id)
        amount = _to_cents(amount_usd, "amount_usd")
        if sid in self._seen:
            raise DuplicateReservationError(f"step {sid!r} already has a reservation")
        if amount > self.available_usd:
            raise OverBudgetError(
                f"reservation {amount} for step {sid!r} exceeds available "
                f"{self.available_usd}"
            )
        self._seen.add(sid)
        self._holds[sid] = amount
        self._append("reserve", sid, amount)
        return amount

    def settle(self, step_id: str, actual_usd: object) -> Decimal:
        """Settle an active hold with the actual charge.

        The unused remainder of the hold is released.  Returns the settled
        amount.  Charging more than the hold is refused.
        """
        sid = _step_id(step_id)
        if sid not in self._holds:
            raise UnreservedStepError(f"step {sid!r} has no active reservation")
        actual = _to_cents(actual_usd, "actual_usd")
        hold = self._holds[sid]
        if actual > hold:
            raise OverBudgetError(
                f"actual {actual} for step {sid!r} exceeds its hold {hold}"
            )
        del self._holds[sid]
        self._settled += actual
        self._append("settle", sid, actual)
        remainder = hold - actual
        if remainder:
            self._released += remainder
            self._append("release", sid, remainder)
        return actual

    def release(self, step_id: str) -> Decimal:
        """Release an active hold without any charge.  Returns the released amount."""
        sid = _step_id(step_id)
        if sid not in self._holds:
            raise UnreservedStepError(f"step {sid!r} has no active reservation")
        hold = self._holds.pop(sid)
        self._released += hold
        self._append("release", sid, hold)
        return hold

    def _append(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount_usd=amount,
                available_after_usd=self.available_usd,
            )
        )
