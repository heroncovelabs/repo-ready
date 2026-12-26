"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Pure standard library.  A :class:`CostLedger` is created with a workflow
budget cap in USD.  Each step first places a reservation hold for an
estimated amount with :meth:`CostLedger.reserve`; when the step finishes it
is settled with :meth:`CostLedger.settle` for its actual charge, and the
unused part of the hold (the released remainder, i.e. a partial refund) goes
back to the available budget.  A hold may also be dropped without charge
with :meth:`CostLedger.release`.

All money is :class:`decimal.Decimal` quantized to whole cents using
``ROUND_HALF_UP``; floats are rejected.  Invariant maintained at all times::

    available = cap - reserved - settled >= 0

Every mutating call appends an :class:`AuditEntry`; :meth:`CostLedger.snapshot`
returns a :class:`BalanceSnapshot` and :meth:`CostLedger.reconcile` verifies
the books.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AUDIT_ACTIONS",
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "CostLedger",
    "LedgerError",
    "to_cents",
]

CENT = Decimal("0.01")

#: Audit actions in the order they can occur.
AUDIT_ACTIONS = ("open", "reserve", "settle", "release")


class LedgerError(ValueError):
    """Raised for invalid amounts, duplicate or unknown steps and invalid transitions."""


class BudgetExceededError(LedgerError):
    """Raised when a reservation or settlement would go past the workflow cap."""


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents.

    Accepts :class:`Decimal`, ``int`` and ``str`` (e.g. ``"12.345"``).  Floats,
    booleans, non-finite values and negative values raise :class:`LedgerError`.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{field} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, ValueError):
        raise LedgerError(f"{field} is not a valid decimal number: {value!r}") from None
    if not amount.is_finite():
        raise LedgerError(f"{field} must be finite, got {value!r}")
    if amount < 0:
        raise LedgerError(f"{field} must not be negative, got {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position of a ledger; all amounts are cent-quantized Decimals."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger event.  ``amount`` is the hold, charge or refund moved."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    available: Decimal


@dataclass
class _Hold:
    reserved: Decimal
    settled: Decimal | None = None
    released: Decimal | None = None


class CostLedger:
    """Track holds, settled charges and released remainders against a cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, _Hold] = {}
        self._active_reserved = Decimal("0.00")
        self._settled_total = Decimal("0.00")
        self._log: list[AuditEntry] = []
        self._record("open", "", Decimal("0.00"))

    # ----- internal helpers -------------------------------------------------

    def _available(self) -> Decimal:
        return self._cap - self._active_reserved - self._settled_total

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                available=self._available(),
            )
        )

    @staticmethod
    def _check_step_id(step_id: object) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError(f"step_id must be a non-empty string, got {step_id!r}")
        return step_id.strip()

    def _hold_for(self, step_id: str, action: str) -> _Hold:
        hold = self._holds.get(step_id)
        if hold is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if hold.settled is not None or hold.released is not None:
            raise LedgerError(f"cannot {action} step {step_id!r}: already closed")
        return hold

    # ----- public API ---------------------------------------------------------

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reserve(self, step_id: object, amount: object) -> Decimal:
        """Place a hold of ``amount`` for a new step and return it, cent-quantized.

        Raises :class:`LedgerError` for a bad step id or amount, or a duplicate
        step, and :class:`BudgetExceededError` when the hold exceeds what is
        available under the cap.
        """
        sid = self._check_step_id(step_id)
        hold_amount = to_cents(amount, "amount")
        if sid in self._holds:
            raise LedgerError(f"duplicate reservation for step {sid!r}")
        if hold_amount > self._available():
            raise BudgetExceededError(
                f"reserving {hold_amount} for {sid!r} exceeds available "
                f"{self._available()} under cap {self._cap}"
            )
        self._holds[sid] = _Hold(reserved=hold_amount)
        self._active_reserved += hold_amount
        self._record("reserve", sid, hold_amount)
        return hold_amount

    def settle(self, step_id: object, actual: object) -> Decimal:
        """Settle a reserved step with its ``actual`` charge.

        The hold is closed; the difference between the hold and ``actual`` is
        the released remainder (partial refund) and becomes available again.
        Returns that refund amount.  Raises :class:`BudgetExceededError` when
        ``actual`` is larger than the hold, :class:`LedgerError` for unknown,
        already closed or invalid input.
        """
        sid = self._check_step_id(step_id)
        charge = to_cents(actual, "actual")
        hold = self._hold_for(sid, "settle")
        if charge > hold.reserved:
            raise BudgetExceededError(
                f"actual {charge} for {sid!r} exceeds its reservation {hold.reserved}"
            )
        refund = hold.reserved - charge
        hold.settled = charge
        hold.released = refund
        self._active_reserved -= hold.reserved
        self._settled_total += charge
        self._record("settle", sid, charge)
        return refund

    def release(self, step_id: object) -> Decimal:
        """Drop an open hold without any charge and return the released amount."""
        sid = self._check_step_id(step_id)
        hold = self._hold_for(sid, "release")
        hold.released = hold.reserved
        self._active_reserved -= hold.reserved
        self._record("release", sid, hold.reserved)
        return hold.reserved

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available amounts."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._active_reserved,
            settled=self._settled_total,
            available=self._available(),
        )

    def reconcile(self) -> list[str]:
        """Return a list of problems found in the books; empty when consistent."""
        problems: list[str] = []
        reserved = Decimal("0.00")
        settled = Decimal("0.00")
        for sid, hold in self._holds.items():
            if hold.settled is None and hold.released is None:
                reserved += hold.reserved
            elif hold.settled is not None:
                settled += hold.settled
                if hold.settled + hold.released != hold.reserved:
                    problems.append(f"step {sid!r} does not balance")
        if reserved != self._active_reserved:
            problems.append("reserved total does not match open holds")
        if settled != self._settled_total:
            problems.append("settled total does not match closed holds")
        if self._available() < 0:
            problems.append("available budget is negative")
        return problems
