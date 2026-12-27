"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Pure standard library. :class:`WorkflowCostLedger` tracks:

- ``workflow_cap_usd``: the total budget cap for the workflow;
- per-step reservation holds (``reserve``), which count against the cap;
- actual settled charges per step (``settle``), which release the hold and
  refund any unused remainder back to the available budget;
- ``release`` to drop a hold without any charge.

All money is :class:`decimal.Decimal` quantised to whole cents (ROUND_HALF_UP).
Amounts with more precision than cents are rejected rather than silently
rounded, so every recorded figure is exact.

Every state change appends an ordered :class:`AuditEntry`. ``snapshot()``
returns a deterministic :class:`BalanceSnapshot` of cap, reserved, settled
and available amounts.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedgerError",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class DagCostLedgerError(ValueError):
    """Raised for invalid amounts, duplicate or unknown steps, and over-budget requests."""


def to_cents(value: Any, field: str = "amount") -> Decimal:
    """Convert ``value`` to an exact two-decimal-place Decimal.

    Accepts ``int``, ``str`` and ``Decimal`` (floats are rejected because they
    are not exact). Values with more than two fractional digits raise
    :class:`DagCostLedgerError`; the result is quantised to cents.
    """
    if isinstance(value, bool):
        raise DagCostLedgerError(f"{field} must be a number, not a bool")
    if isinstance(value, float):
        raise DagCostLedgerError(f"{field} must be a Decimal, int or str, not float")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, int):
        amount = Decimal(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise DagCostLedgerError(f"{field} must not be empty")
        try:
            amount = Decimal(text)
        except InvalidOperation as exc:
            raise DagCostLedgerError(f"{field} is not a valid decimal: {value!r}") from exc
    else:
        raise DagCostLedgerError(f"{field} must be a Decimal, int or str")
    if not amount.is_finite():
        raise DagCostLedgerError(f"{field} must be finite")
    if amount.as_tuple().exponent < -2:
        raise DagCostLedgerError(f"{field} has more than two decimal places: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _positive(value: Any, field: str) -> Decimal:
    amount = to_cents(value, field)
    if amount <= _ZERO:
        raise DagCostLedgerError(f"{field} must be greater than zero")
    return amount


def _non_negative(value: Any, field: str) -> Decimal:
    amount = to_cents(value, field)
    if amount < _ZERO:
        raise DagCostLedgerError(f"{field} must not be negative")
    return amount


def _step_name(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DagCostLedgerError("step must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger event."""

    sequence: int
    action: str
    step: str | None
    amount: Decimal
    note: str


@dataclass(frozen=True)
class BalanceSnapshot:
    """Deterministic balance view; all values are cent-quantised Decimals."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass
class _Hold:
    reserved: Decimal
    settled: Decimal | None = None
    released: Decimal | None = None


class WorkflowCostLedger:
    """Budget ledger for one workflow with per-step holds and settlements."""

    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = _positive(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, _Hold] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._audit: list[AuditEntry] = []

    # -- internal helpers -------------------------------------------------

    def _log(self, action: str, step: str | None, amount: Decimal, note: str) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step=step,
                amount=amount,
                note=note,
            )
        )

    # -- public API -------------------------------------------------------

    def reserve(self, step: Any, amount: Any) -> Decimal:
        """Place a hold of ``amount`` for ``step``; refuses past the cap.

        Returns the reserved amount. Raises :class:`DagCostLedgerError` for
        non-positive amounts, duplicate step reservations or when the hold
        would exceed the available budget.
        """
        name = _step_name(step)
        hold_amount = _positive(amount, "amount")
        if name in self._holds:
            raise DagCostLedgerError(f"step {name!r} already has a reservation")
        if self._reserved + self._settled + hold_amount > self._cap:
            raise DagCostLedgerError(
                f"reserving {hold_amount} for {name!r} exceeds workflow cap {self._cap}"
            )
        self._holds[name] = _Hold(reserved=hold_amount)
        self._reserved += hold_amount
        self._log("reserve", name, hold_amount, "hold placed")
        return hold_amount

    def settle(self, step: Any, actual: Any) -> Decimal:
        """Charge the actual cost of a reserved step and refund the remainder.

        ``actual`` may be zero but not negative and may not exceed the hold.
        Returns the refunded remainder (reserved minus actual). Settling a step
        with no open reservation, or twice, raises :class:`DagCostLedgerError`.
        """
        name = _step_name(step)
        hold = self._holds.get(name)
        if hold is None:
            raise DagCostLedgerError(f"step {name!r} has no reservation to settle")
        if hold.settled is not None or hold.released is not None:
            raise DagCostLedgerError(f"step {name!r} is already closed")
        charge = _non_negative(actual, "actual")
        if charge > hold.reserved:
            raise DagCostLedgerError(
                f"actual {charge} exceeds reserved {hold.reserved} for {name!r}"
            )
        refund = hold.reserved - charge
        hold.settled = charge
        hold.released = refund
        self._reserved -= hold.reserved
        self._settled += charge
        self._log("settle", name, charge, "charged")
        if refund > _ZERO:
            self._log("refund", name, refund, "unused remainder released")
        return refund

    def release(self, step: Any) -> Decimal:
        """Drop an open hold without charging; returns the released amount."""
        name = _step_name(step)
        hold = self._holds.get(name)
        if hold is None:
            raise DagCostLedgerError(f"step {name!r} has no reservation to release")
        if hold.settled is not None or hold.released is not None:
            raise DagCostLedgerError(f"step {name!r} is already closed")
        freed = hold.reserved
        hold.released = freed
        self._reserved -= freed
        self._log("release", name, freed, "hold released without charge")
        return freed

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available amounts."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all audit entries in the order they were recorded."""
        return tuple(self._audit)

    def reconcile(self) -> dict[str, Decimal]:
        """Check the ledger totals against per-step records.

        Returns the recomputed ``reserved`` and ``settled`` totals and the
        ``available`` balance. Raises :class:`DagCostLedgerError` if the
        running totals disagree with the per-step records.
        """
        open_total = sum(
            (h.reserved for h in self._holds.values() if h.settled is None and h.released is None),
            _ZERO,
        )
        settled_total = sum(
            (h.settled for h in self._holds.values() if h.settled is not None),
            _ZERO,
        )
        if open_total != self._reserved or settled_total != self._settled:
            raise DagCostLedgerError("ledger totals do not match per-step records")
        return {
            "reserved": open_total,
            "settled": settled_total,
            "available": self._cap - open_total - settled_total,
        }
