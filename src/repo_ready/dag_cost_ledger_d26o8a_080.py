"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`CostLedger` tracks one workflow budget cap in USD.  Each step first
places a reservation hold for its estimated cost (:meth:`CostLedger.reserve`);
when the step finishes it is settled with its actual cost
(:meth:`CostLedger.settle`), and the unused part of the hold is released back
to the budget.

All money is :class:`decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``.  Floats are rejected because they cannot represent cents
exactly.

Balances (see :class:`BalanceSnapshot`):

- ``reserved``: sum of open holds;
- ``settled``: sum of actual charges of settled steps;
- ``available``: ``cap - reserved - settled``.

Every successful transition appends an :class:`AuditEntry` with a
monotonically increasing sequence number, so the log order is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "CENT",
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "LedgerError",
    "to_cents",
]

#: Quantum every amount is rounded to.
CENT = Decimal("0.01")

_ZERO = Decimal("0.00")

_STATE_RESERVED = "reserved"
_STATE_SETTLED = "settled"


class LedgerError(ValueError):
    """Raised for malformed amounts, duplicate or unknown steps, invalid
    transitions and reservations that would exceed the workflow cap."""


def _exact(value: object, field: str) -> Decimal:
    """Parse ``value`` into an exact, finite Decimal (no rounding yet).

    Accepts :class:`Decimal`, ``int`` and ``str`` (a plain decimal literal).
    Rejects ``bool``, ``float``, other types, empty or malformed strings and
    non-finite values.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(
            f"{field} must be a Decimal, int or str, got {type(value).__name__}"
        )
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise LedgerError(f"{field} must not be empty")
        try:
            dec = Decimal(text)
        except InvalidOperation:
            raise LedgerError(f"{field} is not a valid decimal: {value!r}") from None
    else:
        dec = Decimal(value)
    if not dec.is_finite():
        raise LedgerError(f"{field} must be finite, got {value!r}")
    return dec


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Return ``value`` rounded half-up to the cent as a Decimal.

    Raises :class:`LedgerError` for the inputs rejected by :func:`_exact`.
    """
    dec = _exact(value, field)
    try:
        return dec.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise LedgerError(f"{field} is too large: {value!r}") from None


def _non_negative(value: object, field: str) -> Decimal:
    """Return ``value`` as cents, rejecting any exact value below zero."""
    if _exact(value, field) < 0:
        raise LedgerError(f"{field} must not be negative, got {value!r}")
    return to_cents(value, field)


def _step_id(step: object) -> str:
    if not isinstance(step, str):
        raise LedgerError(f"step id must be a string, got {type(step).__name__}")
    text = step.strip()
    if not text:
        raise LedgerError("step id must not be empty")
    return text


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a ledger, all quantized to cents."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as ``{"cap", "reserved", "settled", "available"}``
        strings with two decimal places, in that fixed order."""
        return {
            "cap": str(self.cap_usd),
            "reserved": str(self.reserved_usd),
            "settled": str(self.settled_usd),
            "available": str(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition.

    ``action`` is ``"reserve"``, ``"settle"`` or ``"release"``; ``amount`` is the
    amount that action moved (the hold, the actual charge or the released
    remainder).
    """

    seq: int
    action: str
    step: str
    amount: Decimal


class CostLedger:
    """Budget ledger for one multi-step workflow.

    ``workflow_cap_usd`` must be non-negative.  Reservations may never push
    ``reserved + settled`` past the cap.
    """

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _non_negative(workflow_cap_usd, "workflow_cap_usd")
        self._states: dict[str, str] = {}
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def cap_usd(self) -> Decimal:
        return self._cap

    @property
    def reserved_usd(self) -> Decimal:
        return sum(self._holds.values(), _ZERO)

    @property
    def settled_usd(self) -> Decimal:
        return sum(self._charges.values(), _ZERO)

    @property
    def released_usd(self) -> Decimal:
        """Total of all hold remainders released back to the budget."""
        return self._released

    @property
    def available_usd(self) -> Decimal:
        return self._cap - self.reserved_usd - self.settled_usd

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available balances."""
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=self.reserved_usd,
            settled_usd=self.settled_usd,
            available_usd=self.available_usd,
        )

    def reserve(self, step: object, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step`` and return the new snapshot.

        Raises :class:`LedgerError` for a negative or malformed amount, a step
        that was already reserved (open or settled), or an amount that would
        take ``reserved + settled`` past the workflow cap.
        """
        step_id = _step_id(step)
        hold = _non_negative(amount, "amount")
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} is already reserved")
        if self.reserved_usd + self.settled_usd + hold > self._cap:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds the workflow cap "
                f"{self._cap} (available {self.available_usd})"
            )
        self._states[step_id] = _STATE_RESERVED
        self._holds[step_id] = hold
        self._append("reserve", step_id, hold)
        return self.snapshot()

    def settle(self, step: object, actual: object) -> Decimal:
        """Settle ``step`` with its ``actual`` charge and release the remainder.

        Returns the released remainder (``hold - actual``).  Raises
        :class:`LedgerError` if the step has no open hold (never reserved, or
        already settled), if ``actual`` is negative or malformed, or if
        ``actual`` exceeds the hold.
        """
        step_id = _step_id(step)
        if self._states.get(step_id) != _STATE_RESERVED:
            raise LedgerError(f"step {step_id!r} has no open reservation to settle")
        charge = _non_negative(actual, "actual")
        hold = self._holds[step_id]
        if charge > hold:
            raise LedgerError(
                f"actual {charge} for step {step_id!r} exceeds its reservation {hold}"
            )
        remainder = hold - charge
        del self._holds[step_id]
        self._states[step_id] = _STATE_SETTLED
        self._charges[step_id] = charge
        self._append("settle", step_id, charge)
        if remainder > 0:
            self._released += remainder
            self._append("release", step_id, remainder)
        return remainder

    def _append(self, action: str, step: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step, amount))
