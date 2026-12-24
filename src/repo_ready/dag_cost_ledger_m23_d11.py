"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`CostLedger` holds a budget cap for one workflow.  Each step first
reserves an estimated amount and is later settled with its actual charge; the
unused part of the hold is released back to the available balance.

Money is accepted only as :class:`~decimal.Decimal`.  Every amount (including
the cap) must be finite and non-negative, and is converted to whole cents before
it is used.  Holds and charges are rounded with ``ROUND_HALF_UP``; the cap is
rounded down so that it never exceeds the caller's limit.  The invariant
``reserved + settled <= cap`` holds after every operation, and a refused
operation leaves the ledger and its audit log unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP,Context, Decimal, InvalidOperation, localcontext

CENT = Decimal("0.01")

# Private contexts keep results independent of the caller's Decimal context.
# The extra digits for sums mean that adding accepted amounts is always exact.
_AMOUNT_CONTEXT = Context(prec=100, rounding=ROUND_HALF_UP)
_SUM_CONTEXT = Context(prec=110, rounding=ROUND_HALF_UP)
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class NegativeAmountError(LedgerError):
    """An amount was below zero."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """A step that was already reserved was reserved again."""


class UnreservedStepError(LedgerError):
    """A step without an open reservation was settled."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time, each with exactly two decimal places."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return the balances as fixed-point strings in a stable key order."""
        return {
            "cap": f"{self.cap:f}",
            "reserved": f"{self.reserved:f}",
            "settled": f"{self.settled:f}",
            "available": f"{self.available:f}",
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful operation.

    ``sequence`` starts at 1 and increases by one per entry.  ``action`` is
    ``"reserve"`` or ``"settle"``.  ``amount`` is the hold or the actual charge,
    ``released`` is the unused part of the hold returned by a settlement, and
    ``balance`` is the snapshot taken right after the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


class CostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal) -> None:
        """Create an empty ledger.

        A sub-cent cap is rounded down to whole cents.

        Raises ``TypeError`` if the cap is not a ``Decimal``,
        ``NegativeAmountError`` if it is negative and ``ValueError`` if it is
        not finite or too large to hold in cents.
        """
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, rounding=ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._holds: dict[str, Decimal] = {}
        self._seen: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of all unused hold remainders released by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """All successful operations, oldest first."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(_SUM_CONTEXT):
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def reserve(self, step_id: str, amount_usd: Decimal) -> AuditEntry:
        """Place a hold of ``amount_usd`` for ``step_id``.

        A step can be reserved only once, even after it has been settled.

        Raises ``TypeError`` or ``ValueError`` for invalid arguments,
        ``NegativeAmountError``, ``DuplicateReservationError``, or
        ``BudgetExceededError`` if the hold exceeds the available balance.
        """
        _require_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._seen:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise BudgetExceededError(
                f"cannot reserve {amount:f} for step {step_id!r}: only {available:f} available"
            )
        with localcontext(_SUM_CONTEXT):
            self._reserved += amount
        self._holds[step_id] = amount
        self._seen.add(step_id)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal) -> AuditEntry:
        """Replace the hold for ``step_id`` with its actual charge.

        A charge below the hold releases the remainder.  A charge above the
        hold is accepted only if the excess fits in the available balance;
        otherwise the hold stays open.

        Raises ``TypeError`` or ``ValueError`` for invalid arguments,
        ``NegativeAmountError``, ``UnreservedStepError``, or
        ``BudgetExceededError``.
        """
        _require_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        hold = self._holds.get(step_id)
        if hold is None:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        available = self.snapshot().available
        with localcontext(_SUM_CONTEXT):
            limit = hold + available
            if actual > limit:
                raise BudgetExceededError(
                    f"cannot settle {actual:f} for step {step_id!r}: only {limit:f} coverable"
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


def _require_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError("step_id must be a str")
    if not step_id:
        raise ValueError("step_id must not be empty")


def _to_cents(name: str, value: object, *, rounding: str = ROUND_HALF_UP) -> Decimal:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite")
    # Checked before rounding so that e.g. -0.001 is not accepted as zero.
    if value < 0:
        raise NegativeAmountError(f"{name} must be non-negative")
    with localcontext(_AMOUNT_CONTEXT):
        try:
            cents = value.quantize(CENT, rounding=rounding)
        except InvalidOperation:
            raise ValueError(f"{name} is too large") from None
        # Adding zero turns a negative zero into a positive one.
        return cents + _ZERO
