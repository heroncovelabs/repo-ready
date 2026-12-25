"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`DagCostLedger` holds a workflow budget cap in USD.  Each step first
places a reservation hold (:meth:`DagCostLedger.reserve`) and later settles
with its actual charge (:meth:`DagCostLedger.settle`).  Settling releases the
unused part of the hold back to the budget as a partial refund.

All money is :class:`decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``.  Floats are refused because they cannot represent cents
exactly.

Rules:

- amounts must be non-negative, finite, and accepted as ``Decimal``, ``int``
  or ``str``;
- a reservation may not push ``reserved + settled`` past the cap;
- a step can be reserved once; a second reservation is refused;
- only a reserved step can be settled, and its actual charge may not exceed
  its hold.

Every accepted operation appends an :class:`AuditEntry` with a sequence
number, so the log is ordered and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "CENT",
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "LedgerError",
    "to_cents",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget reservations and invalid transitions."""


def to_cents(value: object) -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents.

    Accepts ``Decimal``, ``int`` and ``str``.  Raises :class:`LedgerError` for
    floats, booleans, unparsable or non-finite values and negative amounts.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, int):
        amount = Decimal(value)
    elif isinstance(value, str):
        try:
            amount = Decimal(value.strip())
        except InvalidOperation:
            raise LedgerError(f"amount is not a valid decimal: {value!r}") from None
    else:
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    if not amount.is_finite():
        raise LedgerError(f"amount must be finite, got {value!r}")
    if amount < 0:
        raise LedgerError(f"amount must not be negative, got {value!r}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise LedgerError(f"amount is too large: {value!r}") from None


def _step_name(step: object) -> str:
    if not isinstance(step, str) or not step.strip():
        raise LedgerError(f"step id must be a non-empty string, got {step!r}")
    return step.strip()


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position in USD; ``available = cap - reserved - settled``."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the snapshot with every amount formatted to two decimals."""
        return {
            "cap": f"{self.cap_usd:.2f}",
            "reserved": f"{self.reserved_usd:.2f}",
            "settled": f"{self.settled_usd:.2f}",
            "available": f"{self.available_usd:.2f}",
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ledger event; ``seq`` starts at 1 and increases by one per event."""

    seq: int
    action: str
    step: str
    amount_usd: Decimal


class DagCostLedger:
    """Budget ledger with per-step reservation holds and settlement."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    @property
    def reserved_usd(self) -> Decimal:
        return sum(self._holds.values(), _ZERO)

    @property
    def settled_usd(self) -> Decimal:
        return sum(self._settled.values(), _ZERO)

    @property
    def released_usd(self) -> Decimal:
        """Total of partial refunds released back to the budget so far."""
        return self._released

    @property
    def available_usd(self) -> Decimal:
        return self._cap - self.reserved_usd - self.settled_usd

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=self.reserved_usd,
            settled_usd=self.settled_usd,
            available_usd=self.available_usd,
        )

    def reserve(self, step: str, amount: object) -> Decimal:
        """Place a hold of ``amount`` for ``step`` and return the hold.

        Raises :class:`LedgerError` if the step already has a hold or has been
        settled, or if the hold exceeds the currently available budget.
        """
        name = _step_name(step)
        if name in self._holds or name in self._settled:
            raise LedgerError(f"step {name!r} already has a reservation")
        hold = to_cents(amount)
        if hold > self.available_usd:
            raise LedgerError(
                f"reservation {hold} for step {name!r} exceeds available "
                f"{self.available_usd}"
            )
        self._holds[name] = hold
        self._record("reserve", name, hold)
        return hold

    def settle(self, step: str, actual: object) -> Decimal:
        """Settle ``step`` with its ``actual`` charge and return the refund.

        The hold is consumed; ``hold - actual`` is released back to the budget
        and returned.  Raises :class:`LedgerError` if the step is not currently
        reserved (never reserved, or already settled) or if ``actual`` exceeds
        the hold.
        """
        name = _step_name(step)
        if name not in self._holds:
            raise LedgerError(f"step {name!r} has no open reservation to settle")
        charge = to_cents(actual)
        hold = self._holds[name]
        if charge > hold:
            raise LedgerError(
                f"actual {charge} for step {name!r} exceeds its hold {hold}"
            )
        del self._holds[name]
        self._settled[name] = charge
        self._record("settle", name, charge)
        refund = hold - charge
        if refund:
            self._released += refund
            self._record("release", name, refund)
        return refund

    def _record(self, action: str, step: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step, amount))
