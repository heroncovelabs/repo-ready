"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap in USD. Each step first *reserves* a hold, then is
either *settled* with its actual charge or *released* in full. Settling a step
returns the unused part of its hold (a partial refund).

Rules
-----
* All money is :class:`decimal.Decimal` (``int`` is accepted, ``float`` and
  ``str`` are rejected). Non-finite values are rejected.
* The sign of every amount is checked on the value as given, *before* rounding,
  so ``Decimal("-0.004")`` is refused rather than becoming ``-0.00``.
* After the sign check, amounts are rounded half-up to whole cents.
* Reserved holds plus settled charges may never exceed the cap.
* A charge above its hold is refused (no excess is accepted), so a settled
  step never costs more than it reserved.
* A step can be reserved once. Settling or releasing requires an open hold.
  Closed holds cannot be changed again.
* Every successful operation appends an :class:`AuditEntry`. Refused operations
  leave the ledger unchanged.

Balances
--------
    reserved  = sum of open holds
    settled   = sum of charges on settled holds
    available = cap - reserved - settled

Reconciliation: for every hold, ``amount = charged + refunded`` once closed, and
``amount`` while still open, so ``sum(holds) = settled + released + still_open``.
:meth:`CostLedger.reconcile` checks this from the per-step records.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "CostLedgerError",
    "Hold",
    "Reconciliation",
    "to_cents",
]

_CENT = Decimal("0.01")
_ZERO = Decimal("0.00")
_OPEN = "open"
_SETTLED = "settled"
_RELEASED = "released"


class CostLedgerError(ValueError):
    """Raised for invalid amounts, over-budget requests, and invalid transitions."""


def to_cents(value: object, name: str = "amount") -> Decimal:
    """Validate ``value`` as a non-negative money amount and round it to cents.

    The sign and finiteness are checked on the raw value, before rounding.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise CostLedgerError(f"{name} must be a Decimal or int, got {type(value).__name__}")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(value)
    except InvalidOperation as exc:  # pragma: no cover - defensive
        raise CostLedgerError(f"{name} is not a valid decimal") from exc
    if not dec.is_finite():
        raise CostLedgerError(f"{name} must be finite")
    if dec < 0:
        raise CostLedgerError(f"{name} must not be negative")
    return dec.quantize(_CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balance of a workflow at one point in time, rounded to cents."""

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


@dataclass
class Hold:
    """Reservation for one step. ``charged`` and ``refunded`` are set on close."""

    step_id: str
    amount: Decimal
    state: str = _OPEN
    charged: Decimal = _ZERO
    refunded: Decimal = _ZERO


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, with the balance right after it."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class Reconciliation:
    """Totals used to check ``holds = settled + released + still_open``."""

    holds: Decimal
    settled: Decimal
    released: Decimal
    still_open: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds == self.settled + self.released + self.still_open


@dataclass
class CostLedger:
    """Budget ledger for one workflow. Holds are kept in reservation order."""

    workflow_cap_usd: Decimal
    _holds: dict[str, Hold] = field(default_factory=dict, init=False, repr=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.workflow_cap_usd = to_cents(self.workflow_cap_usd, "workflow_cap_usd")

    # -- balances -----------------------------------------------------------
    def _reserved(self) -> Decimal:
        return sum((h.amount for h in self._holds.values() if h.state == _OPEN), _ZERO)

    def _settled(self) -> Decimal:
        return sum((h.charged for h in self._holds.values()), _ZERO)

    def _released(self) -> Decimal:
        return sum((h.refunded for h in self._holds.values()), _ZERO)

    def snapshot(self) -> BalanceSnapshot:
        reserved = self._reserved()
        settled = self._settled()
        return BalanceSnapshot(
            cap=self.workflow_cap_usd,
            reserved=reserved,
            settled=settled,
            available=self.workflow_cap_usd - reserved - settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def hold(self, step_id: str) -> Hold | None:
        """Return the hold for ``step_id`` or ``None`` if never reserved."""
        return self._holds.get(step_id)

    # -- transitions --------------------------------------------------------
    @staticmethod
    def _check_step_id(step_id: object) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise CostLedgerError("step_id must be a non-empty string")
        return step_id

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        snap = self.snapshot()
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                reserved=snap.reserved,
                settled=snap.settled,
                available=snap.available,
            )
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for a new step, if the cap allows it."""
        step_id = self._check_step_id(step_id)
        hold_amount = to_cents(amount, "amount")
        if step_id in self._holds:
            raise CostLedgerError(f"step {step_id!r} already has a reservation")
        snap = self.snapshot()
        if hold_amount > snap.available:
            raise CostLedgerError(
                f"hold {hold_amount} for step {step_id!r} exceeds available {snap.available}"
            )
        self._holds[step_id] = Hold(step_id=step_id, amount=hold_amount)
        self._record("reserve", step_id, hold_amount)
        return self.snapshot()

    def _open_hold(self, step_id: str, verb: str) -> Hold:
        step_id = self._check_step_id(step_id)
        hold = self._holds.get(step_id)
        if hold is None:
            raise CostLedgerError(f"cannot {verb} unreserved step {step_id!r}")
        if hold.state != _OPEN:
            raise CostLedgerError(f"cannot {verb} step {step_id!r}: hold is {hold.state}")
        return hold

    def settle(self, step_id: str, charge: object) -> BalanceSnapshot:
        """Settle an open hold with its actual charge; the remainder is refunded."""
        hold = self._open_hold(step_id, "settle")
        actual = to_cents(charge, "charge")
        if actual > hold.amount:
            raise CostLedgerError(
                f"charge {actual} for step {step_id!r} exceeds its hold {hold.amount}"
            )
        hold.state = _SETTLED
        hold.charged = actual
        hold.refunded = hold.amount - actual
        self._record("settle", step_id, actual)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Release an open hold in full without any charge."""
        hold = self._open_hold(step_id, "release")
        hold.state = _RELEASED
        hold.refunded = hold.amount
        self._record("release", step_id, hold.amount)
        return self.snapshot()

    # -- reconciliation -----------------------------------------------------
    def reconcile(self) -> Reconciliation:
        """Check ``holds = settled + released + still_open`` from per-step records.

        Raises :class:`CostLedgerError` if the identity does not hold.
        """
        holds = sum((h.amount for h in self._holds.values()), _ZERO)
        still_open = sum((h.amount for h in self._holds.values() if h.state == _OPEN), _ZERO)
        result = Reconciliation(
            holds=holds,
            settled=self._settled(),
            released=self._released(),
            still_open=still_open,
        )
        if not result.balanced:
            raise CostLedgerError(f"ledger does not reconcile: {result}")
        return result
