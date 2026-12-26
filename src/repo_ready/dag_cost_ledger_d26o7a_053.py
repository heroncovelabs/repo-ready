"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

:class:`WorkflowCostLedger` tracks one workflow budget cap.  Each step first
places a reservation hold (:meth:`WorkflowCostLedger.reserve`); the hold is
then either settled with the actual charge (:meth:`WorkflowCostLedger.settle`),
where any unused remainder is refunded to the budget, or released in full
without a charge (:meth:`WorkflowCostLedger.release`).

All money is :class:`decimal.Decimal` quantized to whole cents with
``ROUND_HALF_UP``.  ``float`` inputs are rejected because they are not exact.

Balances, always in cents:

- ``reserved``: sum of the open (not yet settled or released) holds;
- ``settled``: sum of the actual charges of settled steps;
- ``available``: ``cap - reserved - settled``, never negative.

Every mutation appends one :class:`AuditEntry` with a sequence number, so the
log is ordered and deterministic.

Errors (all subclasses of :class:`LedgerError`, itself a :class:`ValueError`):

- :class:`BudgetExceededError`: a hold would commit past the cap, or a charge
  exceeds its hold;
- :class:`DuplicateStepError`: a step already has a reservation;
- :class:`UnreservedStepError`: a step was never reserved;
- :class:`InvalidTransitionError`: the step is not in the state the operation
  requires (for example settling a released or already settled step).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "DuplicateStepError",
    "InvalidTransitionError",
    "LedgerError",
    "UnreservedStepError",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

_OPEN = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class BudgetExceededError(LedgerError):
    """A hold or charge would exceed the workflow budget or its hold."""


class DuplicateStepError(LedgerError):
    """The step already has a reservation (open, settled or released)."""


class UnreservedStepError(LedgerError):
    """The step has never been reserved."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that allows the requested operation."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all quantized to cents."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as fixed two-decimal strings, in a stable order."""
        return {
            "cap_usd": _format(self.cap_usd),
            "reserved_usd": _format(self.reserved_usd),
            "settled_usd": _format(self.settled_usd),
            "available_usd": _format(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ledger mutation.

    ``amount_usd`` is the hold for ``reserve``, the actual charge for
    ``settle`` and zero for ``release``.  ``released_usd`` is the amount
    returned to the budget by the operation (the unused remainder for
    ``settle``, the whole hold for ``release``, zero for ``reserve``).
    """

    sequence: int
    action: str
    step_id: str
    amount_usd: Decimal
    released_usd: Decimal


@dataclass
class _Hold:
    amount: Decimal
    state: str = _OPEN
    charged: Decimal = ZERO
    refunded: Decimal = ZERO


def _format(value: Decimal) -> str:
    return f"{value:.2f}"


def _money(value: object, field_name: str) -> Decimal:
    """Parse ``value`` into a non-negative Decimal rounded to whole cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise ValueError(
            f"{field_name} must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        amount = Decimal(value) if not isinstance(value, Decimal) else value
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field_name} is not a valid decimal: {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"{field_name} must not be negative, got {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"step_id must be a non-empty string, got {value!r}")
    return value.strip()


class WorkflowCostLedger:
    """Budget cap with per-step reservation holds, settlements and audit log."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, _Hold] = {}
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Ordered audit entries recorded so far."""
        return tuple(self._log)

    def _reserved(self) -> Decimal:
        return sum(
            (h.amount for h in self._holds.values() if h.state == _OPEN), ZERO
        )

    def _settled(self) -> Decimal:
        return sum(
            (h.charged for h in self._holds.values() if h.state == _SETTLED), ZERO
        )

    def _record(
        self, action: str, step: str, amount: Decimal, released: Decimal
    ) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step,
                amount_usd=amount,
                released_usd=released,
            )
        )

    def snapshot(self) -> BalanceSnapshot:
        """Return cap, reserved, settled and available balances."""
        reserved = self._reserved()
        settled = self._settled()
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=reserved,
            settled_usd=settled,
            available_usd=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> Decimal:
        """Place a hold of ``amount_usd`` for ``step_id`` and return it.

        Raises :class:`DuplicateStepError` if the step already has any hold,
        :class:`BudgetExceededError` if the hold exceeds the available budget,
        and :class:`ValueError` for a malformed or negative amount.
        """
        step = _step_id(step_id)
        amount = _money(amount_usd, "amount_usd")
        if step in self._holds:
            raise DuplicateStepError(f"step {step!r} already has a reservation")
        available = self.snapshot().available_usd
        if amount > available:
            raise BudgetExceededError(
                f"reserving {_format(amount)} for {step!r} exceeds available "
                f"{_format(available)}"
            )
        self._holds[step] = _Hold(amount=amount)
        self._record("reserve", step, amount, ZERO)
        return amount

    def settle(self, step_id: str, actual_usd: object) -> Decimal:
        """Charge ``actual_usd`` against the hold of ``step_id``.

        The unused remainder of the hold is released back to the budget.
        Returns the charged amount.  Raises :class:`UnreservedStepError` for a
        step that was never reserved, :class:`InvalidTransitionError` if it is
        not open, and :class:`BudgetExceededError` if ``actual_usd`` is larger
        than the hold.
        """
        step = _step_id(step_id)
        hold = self._open_hold(step, "settle")
        actual = _money(actual_usd, "actual_usd")
        if actual > hold.amount:
            raise BudgetExceededError(
                f"charge {_format(actual)} for {step!r} exceeds its hold "
                f"{_format(hold.amount)}"
            )
        refund = hold.amount - actual
        hold.state = _SETTLED
        hold.charged = actual
        hold.refunded = refund
        self._record("settle", step, actual, refund)
        return actual

    def release(self, step_id: str) -> Decimal:
        """Release the open hold of ``step_id`` without a charge.

        Returns the released amount.  Raises :class:`UnreservedStepError` or
        :class:`InvalidTransitionError` as for :meth:`settle`.
        """
        step = _step_id(step_id)
        hold = self._open_hold(step, "release")
        hold.state = _RELEASED
        hold.refunded = hold.amount
        self._record("release", step, ZERO, hold.amount)
        return hold.amount

    def _open_hold(self, step: str, action: str) -> _Hold:
        hold = self._holds.get(step)
        if hold is None:
            raise UnreservedStepError(f"cannot {action} unreserved step {step!r}")
        if hold.state != _OPEN:
            raise InvalidTransitionError(
                f"cannot {action} step {step!r}: it is already {hold.state}"
            )
        return hold

    def reconcile(self) -> BalanceSnapshot:
        """Check internal consistency and return the snapshot.

        Verifies each hold's state invariants, that the audit log's settled
        charges equal the settled balance, and that cap equals reserved +
        settled + available.  Raises :class:`LedgerError` on any mismatch.
        """
        for step, hold in self._holds.items():
            if hold.state == _OPEN and (hold.charged or hold.refunded):
                raise LedgerError(f"open step {step!r} has charges recorded")
            if hold.state != _OPEN and hold.charged + hold.refunded != hold.amount:
                raise LedgerError(f"step {step!r} does not balance to its hold")
        snap = self.snapshot()
        logged = sum(
            (e.amount_usd for e in self._log if e.action == "settle"), ZERO
        )
        if logged != snap.settled_usd:
            raise LedgerError("audit log settled total does not match balance")
        if snap.reserved_usd + snap.settled_usd + snap.available_usd != snap.cap_usd:
            raise LedgerError("cap does not equal reserved + settled + available")
        return snap
