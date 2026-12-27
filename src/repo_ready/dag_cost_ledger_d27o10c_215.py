"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap. Each step first *reserves* a hold against the
cap, then is either *settled* with an actual charge or *released* without
charge. Settling a step returns any unused part of its hold (a partial
refund) to the available budget.

Rules
-----
* All money is :class:`decimal.Decimal`; floats are rejected.
* Every amount is checked for sign on the value as given, *before* any
  rounding, so ``-0.004`` is refused rather than rounding to ``-0.00``.
  Accepted amounts are then rounded half-up to whole cents.
* A reservation is refused if it would push reserved + settled past the cap.
* A charge above its hold is refused (no excess is ever accepted), so the
  reconciliation identity is always::

      total_held == total_settled + total_released + open_holds

* Each step can be reserved once, then settled or released exactly once.
* Only successful operations change state and are written to the audit log.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Literal

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "Reconciliation",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")

StepState = Literal["reserved", "settled", "released"]


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget requests and invalid transitions."""


def to_cents(value: object, field_name: str = "amount") -> Decimal:
    """Validate a money amount and return it rounded half-up to cents.

    Accepts ``Decimal``, ``int`` or ``str``. Rejects ``bool``, ``float``,
    non-finite values and negative values (checked before rounding).
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{field_name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, (int, str)):
        try:
            amount = Decimal(value)
        except (InvalidOperation, ValueError) as exc:
            raise LedgerError(f"{field_name} is not a valid decimal: {value!r}") from exc
    else:
        raise LedgerError(f"{field_name} must be Decimal, int or str, not {type(value).__name__}")
    if not amount.is_finite():
        raise LedgerError(f"{field_name} must be finite")
    # Sign check on the raw value: -0.004 must not slip through as -0.00.
    if amount < 0 or amount.is_signed():
        raise LedgerError(f"{field_name} must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balance of the workflow at one point in time (all values in cents)."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, ordered by ``seq``."""

    seq: int
    action: Literal["cap", "reserve", "settle", "release"]
    step_id: str | None
    amount: Decimal
    refund: Decimal
    available_after: Decimal


@dataclass(frozen=True)
class Reconciliation:
    """Totals for the identity ``held == settled + released + open``."""

    total_held: Decimal
    total_settled: Decimal
    total_released: Decimal
    open_holds: Decimal
    excess: Decimal

    @property
    def balanced(self) -> bool:
        return self.total_held + self.excess == (
            self.total_settled + self.total_released + self.open_holds
        )


@dataclass
class _Hold:
    amount: Decimal
    state: StepState = "reserved"
    charged: Decimal = Decimal("0.00")


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow.

    Use :meth:`reserve`, then :meth:`settle` or :meth:`release` per step.
    """

    workflow_cap_usd: Decimal | int | str
    _cap: Decimal = field(init=False)
    _holds: dict[str, _Hold] = field(init=False, default_factory=dict)
    _audit: list[AuditEntry] = field(init=False, default_factory=list)
    _total_held: Decimal = field(init=False, default=Decimal("0.00"))
    _total_released: Decimal = field(init=False, default=Decimal("0.00"))

    def __post_init__(self) -> None:
        self._cap = to_cents(self.workflow_cap_usd, "workflow_cap_usd")
        self._log("cap", None, self._cap, Decimal("0.00"))

    # ----- internal helpers -------------------------------------------------

    def _reserved(self) -> Decimal:
        return sum(
            (h.amount for h in self._holds.values() if h.state == "reserved"),
            Decimal("0.00"),
        )

    def _settled(self) -> Decimal:
        return sum(
            (h.charged for h in self._holds.values() if h.state == "settled"),
            Decimal("0.00"),
        )

    def _available(self) -> Decimal:
        return self._cap - self._reserved() - self._settled()

    def _log(self, action: str, step_id: str | None, amount: Decimal, refund: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,  # type: ignore[arg-type]
                step_id=step_id,
                amount=amount,
                refund=refund,
                available_after=self._available(),
            )
        )

    @staticmethod
    def _check_step_id(step_id: object) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _open_hold(self, step_id: str, action: str) -> _Hold:
        hold = self._holds.get(step_id)
        if hold is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if hold.state != "reserved":
            raise LedgerError(f"cannot {action} step {step_id!r}: already {hold.state}")
        return hold

    # ----- public operations ------------------------------------------------

    def reserve(self, step_id: str, amount: object) -> None:
        """Place a hold of ``amount`` for ``step_id``, refused if over budget."""
        step_id = self._check_step_id(step_id)
        hold_amount = to_cents(amount, "amount")
        if step_id in self._holds:
            raise LedgerError(f"duplicate reservation for step {step_id!r}")
        available = self._available()
        if hold_amount > available:
            raise LedgerError(
                f"reservation {hold_amount} for step {step_id!r} exceeds "
                f"available budget {available}"
            )
        self._holds[step_id] = _Hold(amount=hold_amount)
        self._total_held += hold_amount
        self._log("reserve", step_id, hold_amount, Decimal("0.00"))

    def settle(self, step_id: str, charge: object) -> Decimal:
        """Charge ``charge`` against the hold; return the refunded remainder.

        A charge above the hold is refused. The unused part of the hold is
        released back to the available budget.
        """
        step_id = self._check_step_id(step_id)
        charge_amount = to_cents(charge, "charge")
        hold = self._open_hold(step_id, "settle")
        if charge_amount > hold.amount:
            raise LedgerError(
                f"charge {charge_amount} for step {step_id!r} exceeds its hold {hold.amount}"
            )
        refund = hold.amount - charge_amount
        hold.state = "settled"
        hold.charged = charge_amount
        self._total_released += refund
        self._log("settle", step_id, charge_amount, refund)
        return refund

    def release(self, step_id: str) -> Decimal:
        """Cancel the hold for ``step_id`` without charge; return the amount freed."""
        step_id = self._check_step_id(step_id)
        hold = self._open_hold(step_id, "release")
        hold.state = "released"
        self._total_released += hold.amount
        self._log("release", step_id, hold.amount, hold.amount)
        return hold.amount

    # ----- reporting --------------------------------------------------------

    def snapshot(self) -> BalanceSnapshot:
        """Return cap, reserved, settled and available balances in cents."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved(),
            settled=self._settled(),
            available=self._available(),
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all successful operations in the order they happened."""
        return tuple(self._audit)

    def reconcile(self) -> Reconciliation:
        """Return totals; ``balanced`` is True when holds match outcomes."""
        return Reconciliation(
            total_held=self._total_held,
            total_settled=self._settled(),
            total_released=self._total_released,
            open_holds=self._reserved(),
            excess=Decimal("0.00"),
        )
