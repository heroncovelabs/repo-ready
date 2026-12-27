"""Exact-Decimal cost ledger for multi-step workflows.

:class:`CostLedger` holds a workflow budget cap and tracks, per step:

- a *reservation hold* taken before the step runs (``reserve``);
- the *actual settled charge* recorded when the step finishes (``settle``);
- the *released remainder* (hold minus actual charge) returned to the budget
  when a step settles for less than it reserved.

All money is :class:`decimal.Decimal` quantized to whole cents using
``ROUND_HALF_UP``.  Floats are refused because they cannot represent cent
amounts exactly; ``int``, ``str`` and ``Decimal`` inputs are accepted.

Invariants: ``reserved + settled + available == cap`` at all times, and
``available`` never goes negative.  Every successful transition appends an
:class:`AuditEntry` with a sequence number starting at 1, so
:meth:`CostLedger.reconcile` can rebuild the balances from the log and
compare them with the live state.

Errors all derive from :class:`LedgerError` (a ``ValueError``):
:class:`BudgetExceededError` when a hold or charge would pass the cap, and
:class:`StepStateError` for duplicate reservations or invalid step transitions.
Refused operations change nothing and write no audit entry.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "CostLedger",
    "LedgerError",
    "StepStateError",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for every ledger error."""


class BudgetExceededError(LedgerError):
    """A reservation or charge would pass the workflow cap or its hold."""


class StepStateError(LedgerError):
    """A step transition is invalid (duplicate, unreserved or already settled)."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances; all amounts are cent-quantized Decimals."""

    workflow_id: str
    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return a deterministic mapping with amounts as fixed-point strings."""
        return {
            "workflow_id": self.workflow_id,
            "cap_usd": str(self.cap_usd),
            "reserved_usd": str(self.reserved_usd),
            "settled_usd": str(self.settled_usd),
            "available_usd": str(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ledger event; ``action`` is ``reserve``, ``settle`` or ``release``."""

    seq: int
    action: str
    step_id: str
    amount_usd: Decimal


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string, got {value!r}")
    return value.strip()


def _money(value: object, field: str) -> Decimal:
    """Parse a non-negative amount and round it half-up to the cent."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise ValueError(f"{field} must be a Decimal, int or str amount, got {value!r}")
    if isinstance(value, Decimal):
        raw = value
    elif isinstance(value, int):
        raw = Decimal(value)
    else:
        try:
            raw = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{field} is not a valid amount: {value!r}") from None
    if not raw.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if raw < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    try:
        return raw.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise ValueError(f"{field} is too large: {value!r}") from None


class CostLedger:
    """Budget ledger with per-step reservation holds and settlements."""

    def __init__(self, workflow_id: str, workflow_cap_usd: object) -> None:
        self.workflow_id = _text(workflow_id, "workflow_id")
        cap = _money(workflow_cap_usd, "workflow_cap_usd")
        if cap <= 0:
            raise ValueError(f"workflow_cap_usd must be positive, got {workflow_cap_usd!r}")
        self._cap = cap
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._released = ZERO
        self._log: list[AuditEntry] = []

    @property
    def cap_usd(self) -> Decimal:
        return self._cap

    @property
    def released_usd(self) -> Decimal:
        """Total remainders returned to the budget by partial settlements."""
        return self._released

    def _reserved_total(self) -> Decimal:
        return sum(self._holds.values(), ZERO)

    def _settled_total(self) -> Decimal:
        return sum(self._settled.values(), ZERO)

    def available(self) -> Decimal:
        return self._cap - self._reserved_total() - self._settled_total()

    def _append(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    def reserve(self, step_id: object, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for a new step and return the balances.

        Raises :class:`StepStateError` if the step already holds or settled a
        reservation, and :class:`BudgetExceededError` if the hold would pass
        the cap.
        """
        step = _text(step_id, "step_id")
        amount = _money(amount_usd, "amount_usd")
        if step in self._holds or step in self._settled:
            raise StepStateError(f"step {step!r} is already reserved")
        if amount > self.available():
            raise BudgetExceededError(
                f"reserving {amount} for {step!r} exceeds available {self.available()}"
            )
        self._holds[step] = amount
        self._append("reserve", step, amount)
        return self.balance_snapshot()

    def settle(self, step_id: object, actual_usd: object) -> BalanceSnapshot:
        """Record the actual charge for a reserved step and release the remainder.

        Raises :class:`StepStateError` if the step has no open hold (never
        reserved, or already settled) and :class:`BudgetExceededError` if the
        actual charge is larger than the hold.
        """
        step = _text(step_id, "step_id")
        if step in self._settled:
            raise StepStateError(f"step {step!r} is already settled")
        if step not in self._holds:
            raise StepStateError(f"step {step!r} has no reservation to settle")
        actual = _money(actual_usd, "actual_usd")
        hold = self._holds[step]
        if actual > hold:
            raise BudgetExceededError(
                f"actual {actual} for {step!r} exceeds its reservation {hold}"
            )
        remainder = hold - actual
        del self._holds[step]
        self._settled[step] = actual
        self._append("settle", step, actual)
        if remainder > 0:
            self._released += remainder
            self._append("release", step, remainder)
        return self.balance_snapshot()

    def balance_snapshot(self) -> BalanceSnapshot:
        """Return cap, reserved, settled and available balances."""
        return BalanceSnapshot(
            workflow_id=self.workflow_id,
            cap_usd=self._cap,
            reserved_usd=self._reserved_total(),
            settled_usd=self._settled_total(),
            available_usd=self.available(),
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all audit entries in the order they were written."""
        return tuple(self._log)

    def reconcile(self) -> BalanceSnapshot:
        """Replay the audit log and check it matches the live balances.

        Raises :class:`LedgerError` when the rebuilt reserved, settled or
        released totals differ from the ledger state.
        """
        holds: dict[str, Decimal] = {}
        settled = ZERO
        released = ZERO
        for entry in self._log:
            if entry.action == "reserve":
                holds[entry.step_id] = entry.amount_usd
            elif entry.action == "settle":
                holds.pop(entry.step_id, None)
                settled += entry.amount_usd
            elif entry.action == "release":
                released += entry.amount_usd
        reserved = sum(holds.values(), ZERO)
        if (
            reserved != self._reserved_total()
            or settled != self._settled_total()
            or released != self._released
        ):
            raise LedgerError("audit log does not match ledger balances")
        return self.balance_snapshot()
