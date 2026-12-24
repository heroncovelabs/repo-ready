"""Exact-Decimal workflow cost ledger with reservation reconciliation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

_CENT = Decimal("0.01")

class LedgerError(ValueError):
    """Base exception for invalid ledger operations."""

class InvalidAmountError(LedgerError):
    """Raised when a monetary amount is invalid."""

class DuplicateReservationError(LedgerError):
    """Raised when a step is reserved more than once."""

class UnknownStepError(LedgerError):
    """Raised when settling a step without a reservation."""

class OverBudgetError(LedgerError):
    """Raised when an operation would exceed the workflow budget."""

def _money(value: Decimal | int | str) -> Decimal:
    """Convert a value to a non-negative, cent-quantized Decimal."""
    if isinstance(value, bool):
        raise InvalidAmountError("amount must be a monetary value")

    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise InvalidAmountError("amount must be a valid decimal") from None

    if not amount.is_finite():
        raise InvalidAmountError("amount must be finite")
    if amount < Decimal("0"):
        raise InvalidAmountError("amount cannot be negative")

    return amount.quantize(_CENT, rounding=ROUND_HALF_UP)

@dataclass(frozen=True)
class BalanceSnapshot:
    """A deterministic point-in-time view of the workflow budget."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self.cap

    @property
    def reserved_usd(self) -> Decimal:
        return self.reserved

    @property
    def settled_usd(self) -> Decimal:
        return self.settled

    @property
    def available_usd(self) -> Decimal:
        return self.available

    def as_dict(self) -> dict[str, Decimal]:
        return {
            "cap": self.cap,
            "reserved": self.reserved,
            "settled": self.settled,
            "available": self.available,
        }

    def __getitem__(self, key: str) -> Decimal:
        return self.as_dict()[key]

@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger mutation."""

    sequence: int
    action: str
    step: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    @property
    def snapshot(self) -> BalanceSnapshot:
        return self.balance

    def as_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step": self.step,
            "amount": self.amount,
            "released": self.released,
            "balance": self.balance.as_dict(),
        }

class WorkflowCostLedger:
    """Track budget reservations and settled workflow step charges."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _money(workflow_cap_usd)
        self._reserved: dict[str, Decimal] = {}
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    @property
    def released_usd(self) -> Decimal:
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    @property
    def reservations(self) -> dict[str, Decimal]:
        return dict(self._reserved)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._reserved.values(), Decimal("0.00"))
        available = self._cap - reserved - self._settled
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            available=available,
        )

    def balance_snapshot(self) -> BalanceSnapshot:
        return self.snapshot()

    def balance(self) -> BalanceSnapshot:
        return self.snapshot()

    def reserve(
        self,
        step: str,
        amount_usd: Decimal | int | str,
    ) -> BalanceSnapshot:
        if not isinstance(step, str) or not step:
            raise LedgerError("step must be a non-empty string")
        if step in self._reserved or any(
            entry.step == step and entry.action == "settle"
            for entry in self._audit
        ):
            raise DuplicateReservationError(f"step already used: {step}")

        amount = _money(amount_usd)
        current = self.snapshot()
        if amount > current.available:
            raise OverBudgetError(
                f"reservation for {step!r} exceeds available budget"
            )

        self._reserved[step] = amount
        snapshot = self.snapshot()
        self._record(
            action="reserve",
            step=step,
            amount=amount,
            released=Decimal("0.00"),
            snapshot=snapshot,
        )
        return snapshot

    def settle(
        self,
        step: str,
        actual_usd: Decimal | int | str,
    ) -> BalanceSnapshot:
        if step not in self._reserved:
            raise UnknownStepError(f"step is not reserved: {step}")

        actual = _money(actual_usd)
        held = self._reserved[step]
        if actual > held:
            raise OverBudgetError(
                f"settled charge for {step!r} exceeds its reservation"
            )

        del self._reserved[step]
        refund = held - actual
        self._settled += actual
        self._released += refund

        snapshot = self.snapshot()
        self._record(
            action="settle",
            step=step,
            amount=actual,
            released=refund,
            snapshot=snapshot,
        )
        return snapshot

    def _record(
        self,
        *,
        action: str,
        step: str,
        amount: Decimal,
        released: Decimal,
        snapshot: BalanceSnapshot,
    ) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step=step,
                amount=amount,
                released=released,
                balance=snapshot,
            )
        )

CostLedger = WorkflowCostLedger
DagCostLedger = WorkflowCostLedger
