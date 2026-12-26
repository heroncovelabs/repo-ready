"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` tracks one workflow budget cap (``workflow_cap_usd``)
and, per step, a *reservation hold* taken before the step runs and an *actual
settled charge* recorded when it finishes.  The remainder of a hold that was
not charged (a partial refund on settlement, or a full release) goes back to
the available budget.

Amounts are :class:`decimal.Decimal` values quantized to whole cents with
``ROUND_HALF_UP``.  ``float`` inputs are refused because they cannot represent
cent amounts exactly; ``int``, ``str`` and ``Decimal`` are accepted.

Balances::

    reserved  = sum of holds that are still open (reserved, not yet settled/released)
    settled   = sum of actual charges recorded by settlement
    available = cap - reserved - settled

Every successful transition appends one :class:`AuditEntry` with a sequence
number, so the log order is deterministic.  Refused operations raise and leave
the ledger unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "ACTIONS",
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateReservationError",
    "Hold",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

#: Audit actions in the order they can occur for a step.
ACTIONS = ("reserve", "settle", "refund", "release")

_OPEN = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class OverBudgetError(LedgerError):
    """A reservation or settlement would exceed the budget or its hold."""


class DuplicateReservationError(LedgerError):
    """A step already holds a reservation in this ledger."""


class InvalidTransitionError(LedgerError):
    """An operation does not apply to the step's current state."""


@dataclass(frozen=True)
class Hold:
    """The reservation of one step; ``status`` is reserved, settled or released."""

    step_id: str
    reserved: Decimal
    status: str
    settled: Decimal = ZERO
    refunded: Decimal = ZERO


@dataclass(frozen=True)
class BalanceSnapshot:
    """Deterministic balances of a ledger at one point in time."""

    workflow_id: str
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as two-decimal strings, keyed by field name."""
        return {
            "workflow_id": self.workflow_id,
            "cap_usd": str(self.cap),
            "reserved_usd": str(self.reserved),
            "settled_usd": str(self.settled),
            "available_usd": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition."""

    seq: int
    action: str
    step_id: str
    amount: Decimal


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents.

    Accepts ``Decimal``, ``int`` and ``str``.  Raises :class:`TypeError` for
    other types (including ``float`` and ``bool``), :class:`ValueError` for
    unparseable, non-finite, negative or out-of-range values.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{field} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value.strip()) if isinstance(value, str) else Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{field} is not a valid decimal amount: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if number < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    try:
        return number.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise ValueError(f"{field} is too large: {value!r}") from None


def _step_id(step_id: object) -> str:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id.strip():
        raise ValueError("step_id must not be empty")
    return step_id.strip()


class WorkflowCostLedger:
    """Budget ledger for one workflow with per-step holds and settlements."""

    def __init__(self, workflow_id: str, workflow_cap_usd: object) -> None:
        if not isinstance(workflow_id, str) or not workflow_id.strip():
            raise ValueError("workflow_id must be a non-empty string")
        self._workflow_id = workflow_id.strip()
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Hold] = {}
        self._log: list[AuditEntry] = []

    @property
    def workflow_id(self) -> str:
        return self._workflow_id

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    def _open_balance(self) -> tuple[Decimal, Decimal]:
        reserved = ZERO
        settled = ZERO
        for hold in self._holds.values():
            if hold.status == _OPEN:
                reserved += hold.reserved
            elif hold.status == _SETTLED:
                settled += hold.settled
        return reserved, settled

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available amounts."""
        reserved, settled = self._open_balance()
        return BalanceSnapshot(
            workflow_id=self._workflow_id,
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Hold ``amount`` for ``step_id`` before the step runs.

        Raises :class:`DuplicateReservationError` if the step already has a hold
        and :class:`OverBudgetError` if ``amount`` exceeds the available budget.
        """
        step = _step_id(step_id)
        held = to_cents(amount)
        if step in self._holds:
            raise DuplicateReservationError(f"step {step!r} already has a reservation")
        available = self.snapshot().available
        if held > available:
            raise OverBudgetError(
                f"reserving {held} for {step!r} exceeds available {available}"
            )
        self._holds[step] = Hold(step_id=step, reserved=held, status=_OPEN)
        self._record("reserve", step, held)
        return self.snapshot()

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the open hold of ``step_id``.

        The unused part of the hold is refunded to the budget and logged as a
        ``refund`` entry.  Raises :class:`InvalidTransitionError` if the step is
        unreserved or already closed, and :class:`OverBudgetError` if ``actual``
        is larger than the hold.
        """
        step = _step_id(step_id)
        hold = self._open_hold(step, "settle")
        charged = to_cents(actual, "actual")
        if charged > hold.reserved:
            raise OverBudgetError(
                f"actual {charged} for {step!r} exceeds its hold {hold.reserved}"
            )
        refund = hold.reserved - charged
        self._holds[step] = Hold(
            step_id=step,
            reserved=hold.reserved,
            status=_SETTLED,
            settled=charged,
            refunded=refund,
        )
        self._record("settle", step, charged)
        if refund > ZERO:
            self._record("refund", step, refund)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the open hold of ``step_id`` and return it to the budget."""
        step = _step_id(step_id)
        hold = self._open_hold(step, "release")
        self._holds[step] = Hold(
            step_id=step,
            reserved=hold.reserved,
            status=_RELEASED,
            refunded=hold.reserved,
        )
        self._record("release", step, hold.reserved)
        return self.snapshot()

    def _open_hold(self, step: str, operation: str) -> Hold:
        hold = self._holds.get(step)
        if hold is None:
            raise InvalidTransitionError(f"cannot {operation} unreserved step {step!r}")
        if hold.status != _OPEN:
            raise InvalidTransitionError(
                f"cannot {operation} step {step!r}: already {hold.status}"
            )
        return hold

    def hold(self, step_id: str) -> Hold | None:
        """Return the hold recorded for ``step_id``, or ``None``."""
        return self._holds.get(_step_id(step_id))

    def holds(self) -> tuple[Hold, ...]:
        """Return all holds sorted by step id."""
        return tuple(self._holds[k] for k in sorted(self._holds))

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return the ordered audit entries recorded so far."""
        return tuple(self._log)
