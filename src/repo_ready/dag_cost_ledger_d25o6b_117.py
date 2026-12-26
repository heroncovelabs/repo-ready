"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`CostLedger` holds a workflow budget cap in USD.  Each step first
reserves a hold (``reserve``); when the step finishes it is settled with its
actual cost (``settle``), which consumes the hold and releases the remainder
back to the budget (a partial refund).  Every amount is a :class:`Decimal`
quantized to whole cents with ``ROUND_HALF_UP``; floats are rejected so no
binary rounding error can enter the books.

Balances, all in USD:

- ``reserved``: sum of the open holds;
- ``settled``: sum of the actual charges of settled steps;
- ``available``: ``cap - reserved - settled``.

Invalid operations raise subclasses of :class:`LedgerError` (itself a
:class:`ValueError`) and leave the ledger unchanged.  Every accepted operation
appends an :class:`AuditEntry` with a sequence number, so the audit log is
ordered and deterministic.  :meth:`CostLedger.reconcile` replays the log and
checks that the books agree with the current state.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "DuplicateStepError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "UnreservedStepError",
]

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class OverBudgetError(LedgerError):
    """A reservation or settlement would exceed the budget or its hold."""


class DuplicateStepError(LedgerError):
    """A step already holds a reservation or has been settled."""


class UnreservedStepError(LedgerError):
    """A step without an open reservation was settled."""


class InvalidTransitionError(LedgerError):
    """A step was settled twice or otherwise moved through an invalid state."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all :class:`Decimal` cents."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as fixed two-decimal strings, in a stable order."""
        return {
            "cap_usd": str(self.cap_usd),
            "reserved_usd": str(self.reserved_usd),
            "settled_usd": str(self.settled_usd),
            "available_usd": str(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger operation.

    ``action`` is ``"reserve"``, ``"settle"`` or ``"release"``.  For
    ``settle`` the amount is the actual charge; for ``release`` it is the
    remainder of the hold returned to the budget.
    """

    seq: int
    action: str
    step_id: str
    amount_usd: Decimal


def _to_cents(value: object, field: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, int):
        amount = Decimal(value)
    elif isinstance(value, str):
        try:
            amount = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{field} is not a decimal number: {value!r}") from None
    else:
        raise ValueError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    if not amount.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise ValueError(f"{field} is out of range: {value!r}") from None


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"step_id must be a non-empty string, got {value!r}")
    return value.strip()


class CostLedger:
    """Budget ledger for one workflow.  See the module docstring for the rules."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._released = Decimal("0.00")
        self._log: list[AuditEntry] = []

    # -- queries -----------------------------------------------------------

    @property
    def cap_usd(self) -> Decimal:
        return self._cap

    @property
    def reserved_usd(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    @property
    def settled_usd(self) -> Decimal:
        return sum(self._charges.values(), Decimal("0.00"))

    @property
    def released_usd(self) -> Decimal:
        """Total remainders returned to the budget by settlements."""
        return self._released

    @property
    def available_usd(self) -> Decimal:
        return self._cap - self.reserved_usd - self.settled_usd

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=self.reserved_usd,
            settled_usd=self.settled_usd,
            available_usd=self.available_usd,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return the accepted operations in the order they happened."""
        return tuple(self._log)

    # -- transitions -------------------------------------------------------

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for ``step_id``.

        Refused with :class:`DuplicateStepError` if the step already has a
        hold or was settled, and with :class:`OverBudgetError` if the hold
        would take reserved plus settled past the cap.
        """
        step = _step_id(step_id)
        amount = _to_cents(amount_usd, "amount_usd")
        if step in self._holds or step in self._charges:
            raise DuplicateStepError(f"step {step!r} already has a reservation")
        if amount > self.available_usd:
            raise OverBudgetError(
                f"reserving {amount} for {step!r} exceeds available {self.available_usd}"
            )
        self._holds[step] = amount
        self._record("reserve", step, amount)
        return self.snapshot()

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the hold of ``step_id``.

        The hold is consumed; any remainder of the hold is released back to
        the budget and logged as a ``release`` entry.  Raises
        :class:`UnreservedStepError` for a step with no open hold,
        :class:`InvalidTransitionError` for a step already settled, and
        :class:`OverBudgetError` when the actual cost exceeds the hold.
        """
        step = _step_id(step_id)
        actual = _to_cents(actual_usd, "actual_usd")
        if step in self._charges:
            raise InvalidTransitionError(f"step {step!r} is already settled")
        if step not in self._holds:
            raise UnreservedStepError(f"step {step!r} has no open reservation")
        hold = self._holds[step]
        if actual > hold:
            raise OverBudgetError(f"actual {actual} for {step!r} exceeds its hold {hold}")
        remainder = hold - actual
        del self._holds[step]
        self._charges[step] = actual
        self._record("settle", step, actual)
        if remainder > 0:
            self._released += remainder
            self._record("release", step, remainder)
        return self.snapshot()

    def reconcile(self) -> BalanceSnapshot:
        """Replay the audit log and check it agrees with the current balances.

        Every reserved cent must end up either settled, released or still
        held.  Raises :class:`LedgerError` when the books do not balance.
        """
        zero = Decimal("0.00")
        reserved_total = zero
        settled_total = zero
        released_total = zero
        for entry in self._log:
            if entry.action == "reserve":
                reserved_total += entry.amount_usd
            elif entry.action == "settle":
                settled_total += entry.amount_usd
            elif entry.action == "release":
                released_total += entry.amount_usd
            else:  # pragma: no cover - the log only holds known actions
                raise LedgerError(f"unknown audit action {entry.action!r}")
        if reserved_total != settled_total + released_total + self.reserved_usd:
            raise LedgerError("audit log does not reconcile with open holds")
        if settled_total != self.settled_usd or released_total != self._released:
            raise LedgerError("audit log does not reconcile with settled charges")
        return self.snapshot()

    def _record(self, action: str, step: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step, amount))
