"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a budget cap. Each step reserves a hold before it runs, then
settles with its actual charge, which must not exceed the hold; the unused
remainder of the hold is released back to the budget. Holds that never settle
can be released in full.

Invariants (all amounts are Decimal, quantized to cents, ROUND_HALF_UP):

    cap == available + reserved + settled
    total_held == settled + released + reserved     (see ``reconcile``)

A charge above its hold is refused (not accepted with an excess), so the
reconciliation identity above always holds.

Amounts are validated on their raw value before any rounding, so a negative
amount such as ``-0.004`` is rejected instead of rounding to ``-0.00``.
Floats are rejected because they cannot represent cents exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Optional, Union

__all__ = [
    "CENT",
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateStepError",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "ReconcileReport",
    "UnknownStepError",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError):
    """An amount is not a finite, non-negative Decimal/int/str value."""


class OverBudgetError(LedgerError):
    """An operation would commit or charge more than the budget allows."""


class DuplicateStepError(LedgerError):
    """A step already has a reservation (open or closed)."""


class UnknownStepError(LedgerError):
    """The step has never been reserved."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that permits the requested operation."""


def _to_cents(value: AmountInput, field_name: str) -> Decimal:
    """Validate the raw amount's sign, then round it to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(
            f"{field_name} must be Decimal, int or str, got {type(value).__name__}"
        )
    if isinstance(value, Decimal):
        raw = value
    else:
        try:
            raw = Decimal(value) if isinstance(value, int) else Decimal(value.strip())
        except (InvalidOperation, ValueError) as exc:
            raise InvalidAmountError(f"{field_name} is not a number: {value!r}") from exc
    if not raw.is_finite():
        raise InvalidAmountError(f"{field_name} must be finite: {value!r}")
    # Sign is checked on the raw value, before rounding.
    if raw < 0:
        raise InvalidAmountError(f"{field_name} must not be negative: {value!r}")
    try:
        # Adding zero normalises -0.00 (from a raw "-0") to 0.00.
        return raw.quantize(CENT, rounding=ROUND_HALF_UP) + Decimal("0.00")
    except InvalidOperation as exc:
        raise InvalidAmountError(f"{field_name} is too large: {value!r}") from exc


@dataclass(frozen=True)
class BalanceSnapshot:
    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def as_dict(self) -> Dict[str, str]:
        return {
            "cap_usd": str(self.cap_usd),
            "reserved_usd": str(self.reserved_usd),
            "settled_usd": str(self.settled_usd),
            "available_usd": str(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str  # "reserve" | "settle" | "release"
    step_id: str
    amount_usd: Decimal


@dataclass(frozen=True)
class ReconcileReport:
    total_held_usd: Decimal
    settled_usd: Decimal
    released_usd: Decimal
    open_usd: Decimal


@dataclass
class _Hold:
    amount: Decimal
    state: str = "open"  # "open" | "settled" | "released"


@dataclass
class WorkflowCostLedger:
    workflow_cap_usd: Decimal | int | str
    _cap: Decimal = field(init=False)
    _holds: Dict[str, _Hold] = field(init=False, default_factory=dict)
    _settled: Decimal = field(init=False, default=Decimal("0.00"))
    _released: Decimal = field(init=False, default=Decimal("0.00"))
    _audit: List[AuditEntry] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self._cap = _to_cents(self.workflow_cap_usd, "workflow_cap_usd")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")

    # -- internal helpers -------------------------------------------------

    def _reserved(self) -> Decimal:
        total = Decimal("0.00")
        for hold in self._holds.values():
            if hold.state == "open":
                total += hold.amount
        return total

    def _total_held(self) -> Decimal:
        total = Decimal("0.00")
        for hold in self._holds.values():
            total += hold.amount
        return total

    def _log(self, action: str, step_id: str, amount: Decimal) -> None:
        self._audit.append(
            AuditEntry(seq=len(self._audit) + 1, action=action, step_id=step_id, amount_usd=amount)
        )

    @staticmethod
    def _check_step_id(step_id: str) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise InvalidAmountError("step_id must be a non-empty string")
        return step_id

    def _open_hold(self, step_id: str) -> _Hold:
        if step_id not in self._holds:
            raise UnknownStepError(f"step {step_id!r} has no reservation")
        hold = self._holds[step_id]
        if hold.state != "open":
            raise InvalidTransitionError(f"step {step_id!r} is already {hold.state}")
        return hold

    # -- public operations ------------------------------------------------

    def reserve(self, step_id: str, amount_usd: AmountInput) -> None:
        """Place a hold for ``step_id``; refused if it would exceed the cap."""
        step_id = self._check_step_id(step_id)
        amount = _to_cents(amount_usd, "amount_usd")
        if step_id in self._holds:
            raise DuplicateStepError(f"step {step_id!r} already has a reservation")
        if amount > self.snapshot().available_usd:
            raise OverBudgetError(
                f"hold {amount} for step {step_id!r} exceeds available budget"
            )
        self._holds[step_id] = _Hold(amount=amount)
        self._log("reserve", step_id, amount)

    def settle(self, step_id: str, actual_usd: AmountInput) -> Decimal:
        """Charge the actual cost of an open hold; return the released remainder.

        A charge above the hold is refused. Any unused part of the hold is
        released back to the budget.
        """
        step_id = self._check_step_id(step_id)
        actual = _to_cents(actual_usd, "actual_usd")
        hold = self._open_hold(step_id)
        if actual > hold.amount:
            raise OverBudgetError(
                f"charge {actual} for step {step_id!r} exceeds its hold {hold.amount}"
            )
        remainder = hold.amount - actual
        hold.state = "settled"
        self._settled += actual
        self._released += remainder
        self._log("settle", step_id, actual)
        if remainder > 0:
            self._log("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel an open hold entirely; return the released amount."""
        step_id = self._check_step_id(step_id)
        hold = self._open_hold(step_id)
        hold.state = "released"
        self._released += hold.amount
        self._log("release", step_id, hold.amount)
        return hold.amount

    def snapshot(self) -> BalanceSnapshot:
        cap = self._cap
        reserved = self._reserved()
        settled = self._settled
        return BalanceSnapshot(
            cap_usd=cap,
            reserved_usd=reserved,
            settled_usd=settled,
            available_usd=cap - reserved - settled,
        )

    def audit_log(self) -> List[AuditEntry]:
        return list(self._audit)

    def hold_state(self, step_id: str) -> Optional[str]:
        hold = self._holds.get(step_id)
        return None if hold is None else hold.state

    def reconcile(self) -> ReconcileReport:
        """Check holds == settled + released + still open; raise if not."""
        report = ReconcileReport(
            total_held_usd=self._total_held(),
            settled_usd=self._settled,
            released_usd=self._released,
            open_usd=self._reserved(),
        )
        if report.total_held_usd != (
            report.settled_usd + report.released_usd + report.open_usd
        ):
            raise LedgerError(f"reconciliation mismatch: {report}")
        return report
