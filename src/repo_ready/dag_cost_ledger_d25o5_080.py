"""Exact-Decimal cost ledger for multi-step workflows.

:class:`WorkflowCostLedger` tracks a workflow budget cap in USD and, per step:

- a reservation hold taken before the step runs (:meth:`reserve`);
- the actual settled charge once the step finishes (:meth:`settle`), which
  releases the unused remainder of the hold back to the available budget
  (a partial refund);
- or a full release of the hold when the step is abandoned (:meth:`release`).

All money is :class:`decimal.Decimal` quantized to whole cents with
``ROUND_HALF_UP``. Inputs may be ``int``, ``str``, ``Decimal`` or ``float``
(floats are converted through their shortest ``str`` form, never binary
arithmetic). Amounts must be finite and non-negative.

Every action is appended to an ordered audit log, and :meth:`snapshot`
returns a deterministic balance: ``available = cap - reserved - settled``.
:meth:`reconcile` checks that every reserved dollar is accounted for as
settled, released, or still held.

Pure standard library.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "InvalidTransitionError",
    "LedgerError",
    "Reconciliation",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised for malformed or out-of-range ledger input."""


class BudgetExceededError(LedgerError):
    """Raised when an action would commit more than the workflow cap allows."""


class InvalidTransitionError(LedgerError):
    """Raised when a step action is not valid for the step's current state."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balance of a workflow at one point in time, all in USD cents."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ledger action; ``sequence`` starts at 1 and increases by 1."""

    sequence: int
    action: str
    step_id: str
    amount_usd: Decimal


@dataclass(frozen=True)
class Reconciliation:
    """Accounting of every reserved dollar.

    ``reserved_total_usd`` is the sum of all holds ever taken; it must equal
    ``settled_usd + released_usd + open_usd`` when ``balanced`` is true.
    """

    reserved_total_usd: Decimal
    settled_usd: Decimal
    released_usd: Decimal
    open_usd: Decimal
    balanced: bool


@dataclass
class _Hold:
    reserved: Decimal
    state: str
    charged: Decimal = Decimal("0.00")
    refunded: Decimal = Decimal("0.00")


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Convert ``value`` to a finite, non-negative Decimal rounded to cents.

    Raises :class:`LedgerError` for booleans, unsupported types, non-numeric
    or non-finite values, negative values, and values too large to represent.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise LedgerError(f"{field} must be a number, got {value!r}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except InvalidOperation:
        raise LedgerError(f"{field} is not a decimal number: {value!r}") from None
    if not amount.is_finite():
        raise LedgerError(f"{field} must be finite, got {value!r}")
    if amount < 0:
        raise LedgerError(f"{field} must not be negative, got {value!r}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise LedgerError(f"{field} is too large: {value!r}") from None


def _step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError(f"step_id must be a non-empty string, got {step_id!r}")
    return step_id.strip()


class WorkflowCostLedger:
    """Budget ledger for one workflow with per-step reservation holds."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, _Hold] = {}
        self._log: list[AuditEntry] = []

    # -- internal helpers -------------------------------------------------

    def _log_action(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    def _reserved_total(self) -> Decimal:
        return sum(
            (h.reserved for h in self._holds.values() if h.state == _RESERVED),
            Decimal("0.00"),
        )

    def _settled_total(self) -> Decimal:
        return sum((h.charged for h in self._holds.values()), Decimal("0.00"))

    def _available(self) -> Decimal:
        return self._cap - self._reserved_total() - self._settled_total()

    def _active_hold(self, step: str, action: str) -> _Hold:
        hold = self._holds.get(step)
        if hold is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step!r}")
        if hold.state != _RESERVED:
            raise InvalidTransitionError(
                f"cannot {action} step {step!r}: it is already {hold.state}"
            )
        return hold

    # -- public API -------------------------------------------------------

    def reserve(self, step_id: str, amount_usd: object) -> None:
        """Hold ``amount_usd`` for ``step_id``.

        Raises :class:`InvalidTransitionError` if the step already has a hold
        (active or finished) and :class:`BudgetExceededError` if the hold
        would exceed the currently available budget.
        """
        step = _step_id(step_id)
        amount = to_cents(amount_usd, "amount_usd")
        if step in self._holds:
            raise InvalidTransitionError(f"duplicate reservation for step {step!r}")
        available = self._available()
        if amount > available:
            raise BudgetExceededError(
                f"reserving {amount} for step {step!r} exceeds available {available}"
            )
        self._holds[step] = _Hold(reserved=amount, state=_RESERVED)
        self._log_action("reserve", step, amount)

    def settle(self, step_id: str, actual_usd: object) -> Decimal:
        """Charge ``actual_usd`` against the hold of ``step_id``.

        The unused remainder of the hold is refunded to the available budget.
        Returns the refunded amount. Raises :class:`InvalidTransitionError` for
        an unreserved or already-finished step and :class:`BudgetExceededError`
        when ``actual_usd`` is larger than the hold.
        """
        step = _step_id(step_id)
        actual = to_cents(actual_usd, "actual_usd")
        hold = self._active_hold(step, "settle")
        if actual > hold.reserved:
            raise BudgetExceededError(
                f"actual {actual} for step {step!r} exceeds its hold {hold.reserved}"
            )
        refund = hold.reserved - actual
        hold.state = _SETTLED
        hold.charged = actual
        hold.refunded = refund
        self._log_action("settle", step, actual)
        if refund > 0:
            self._log_action("refund", step, refund)
        return refund

    def release(self, step_id: str) -> Decimal:
        """Drop the hold of ``step_id`` without any charge; returns the amount freed."""
        step = _step_id(step_id)
        hold = self._active_hold(step, "release")
        hold.state = _RELEASED
        hold.refunded = hold.reserved
        self._log_action("release", step, hold.reserved)
        return hold.reserved

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available amounts."""
        reserved = self._reserved_total()
        settled = self._settled_total()
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=reserved,
            settled_usd=settled,
            available_usd=self._cap - reserved - settled,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all ledger actions in the order they happened."""
        return tuple(self._log)

    def reconcile(self) -> Reconciliation:
        """Account for every reserved dollar as settled, released or still open."""
        zero = Decimal("0.00")
        total = sum((h.reserved for h in self._holds.values()), zero)
        settled = self._settled_total()
        released = sum(
            (h.refunded for h in self._holds.values() if h.state == _RELEASED),
            zero,
        ) + sum((h.refunded for h in self._holds.values() if h.state == _SETTLED), zero)
        open_ = self._reserved_total()
        return Reconciliation(
            reserved_total_usd=total,
            settled_usd=settled,
            released_usd=released,
            open_usd=open_,
            balanced=total == settled + released + open_,
        )
