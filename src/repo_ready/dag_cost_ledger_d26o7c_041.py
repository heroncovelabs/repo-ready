"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`DagCostLedger` tracks one workflow budget cap.  Each step first
places a reservation hold (:meth:`DagCostLedger.reserve`) and later either
settles with its actual charge (:meth:`DagCostLedger.settle`) or cancels the
hold (:meth:`DagCostLedger.release`).  Settling below the hold refunds the
remainder back to the budget.

All money is :class:`decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``.  Accepted inputs are ``Decimal``, ``int`` and ``str``;
``float``, ``bool``, non-finite and negative values are rejected.

Balances:

- ``reserved``: sum of holds that are still open;
- ``settled``: sum of actual charges;
- ``available``: ``cap - reserved - settled``, never negative.

Every successful state change appends an :class:`AuditEntry` with a
sequence number starting at 1, so the log order is deterministic.  Refused
operations change nothing and log nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "CENT",
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "DuplicateStepError",
    "LedgerError",
    "OverBudgetError",
    "Settlement",
    "UnreservedStepError",
]

CENT = Decimal("0.01")

_OPEN = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class DuplicateStepError(LedgerError):
    """A step already has a reservation (open, settled or released)."""


class UnreservedStepError(LedgerError):
    """The step has no open reservation to settle or release."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap allows."""


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger change; ``action`` is reserve, settle, refund or release."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal


@dataclass(frozen=True)
class BalanceSnapshot:
    """Cap, open holds, settled charges and remaining headroom, in cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as cent-precision strings, in fixed key order."""
        return {
            "cap_usd": str(self.cap),
            "reserved_usd": str(self.reserved),
            "settled_usd": str(self.settled),
            "available_usd": str(self.available),
        }


@dataclass(frozen=True)
class Settlement:
    """Outcome of settling a step: the hold, the charge and the refunded remainder."""

    step_id: str
    held: Decimal
    charged: Decimal
    released: Decimal


@dataclass
class _Step:
    state: str
    held: Decimal
    charged: Decimal = Decimal("0.00")


def to_cents(value: object, field: str) -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents.

    Raises :class:`ValueError` for other types (including ``float`` and
    ``bool``), malformed or non-finite numbers, negatives and amounts too
    large to represent.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise ValueError(f"{field} must be a Decimal, int or str, got {value!r}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
        if not amount.is_finite():
            raise ValueError(f"{field} must be a finite number, got {value!r}")
        if amount < 0:
            raise ValueError(f"{field} must not be negative, got {value!r}")
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise ValueError(f"{field} is not a valid decimal amount: {value!r}") from None


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"step_id must be a non-empty string, got {value!r}")
    return value.strip()


class DagCostLedger:
    """Budget ledger for one workflow; see the module docstring for the rules."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Audit entries in the order they happened."""
        return tuple(self._log)

    def _reserved(self, exclude: str | None = None) -> Decimal:
        return sum(
            (s.held for k, s in self._steps.items() if s.state == _OPEN and k != exclude),
            Decimal("0.00"),
        )

    def _settled(self) -> Decimal:
        return sum(
            (s.charged for s in self._steps.values() if s.state == _SETTLED),
            Decimal("0.00"),
        )

    def _log_change(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        reserved = self._reserved()
        settled = self._settled()
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold of ``amount`` for ``step_id`` and return the held cents.

        Raises :class:`DuplicateStepError` if the step was ever reserved and
        :class:`OverBudgetError` if the hold does not fit in the available budget.
        """
        step = _step_id(step_id)
        held = to_cents(amount, "amount")
        if step in self._steps:
            raise DuplicateStepError(f"step {step!r} already has a reservation")
        if held > self.snapshot().available:
            raise OverBudgetError(
                f"hold {held} for step {step!r} exceeds available budget"
            )
        self._steps[step] = _Step(state=_OPEN, held=held)
        self._log_change("reserve", step, held)
        return held

    def settle(self, step_id: str, actual: object) -> Settlement:
        """Settle an open hold with the actual charge.

        A charge below the hold refunds the remainder; a charge above it draws
        the excess from the available budget.  Raises
        :class:`UnreservedStepError` if the step has no open hold and
        :class:`OverBudgetError` if the excess does not fit.
        """
        step = _step_id(step_id)
        entry = self._steps.get(step)
        if entry is None or entry.state != _OPEN:
            raise UnreservedStepError(f"step {step!r} has no open reservation")
        charged = to_cents(actual, "actual")
        headroom = self._cap - self._reserved(exclude=step) - self._settled()
        if charged > headroom:
            raise OverBudgetError(
                f"charge {charged} for step {step!r} exceeds available budget"
            )
        released = entry.held - charged if charged < entry.held else Decimal("0.00")
        entry.state = _SETTLED
        entry.charged = charged
        self._log_change("settle", step, charged)
        if released > 0:
            self._log_change("refund", step, released)
        return Settlement(step, entry.held, charged, released)

    def release(self, step_id: str) -> Decimal:
        """Cancel an open hold without charge and return the freed cents."""
        step = _step_id(step_id)
        entry = self._steps.get(step)
        if entry is None or entry.state != _OPEN:
            raise UnreservedStepError(f"step {step!r} has no open reservation")
        entry.state = _RELEASED
        self._log_change("release", step, entry.held)
        return entry.held
