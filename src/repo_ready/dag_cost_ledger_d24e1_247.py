"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

The ledger tracks one workflow budget cap (``workflow_cap_usd``). Each step
first places a reservation hold for its estimated cost. When the step
settles, the actual charge is recorded and the unused remainder of the hold
is released back to the available balance (a partial refund). A step may
also be released without any charge.

Invariant::

    cap = reserved + settled + available

Every amount is a :class:`decimal.Decimal` quantized to whole cents using
``ROUND_HALF_UP``. Floats are rejected so that no binary rounding error can
enter the books.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "CostLedgerError",
    "DuplicateReservationError",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerReconciliationError",
    "OverBudgetError",
    "UnreservedStepError",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

AmountLike = Union[Decimal, int, str]


class CostLedgerError(ValueError):
    """Base class for all ledger errors."""


class InvalidAmountError(CostLedgerError):
    """An amount or cap is not a finite, non-negative decimal value."""


class OverBudgetError(CostLedgerError):
    """An operation would commit more than the workflow cap allows."""


class DuplicateReservationError(CostLedgerError):
    """A step already has a reservation (held, settled or released)."""


class UnreservedStepError(CostLedgerError):
    """A step has no reservation at all."""


class InvalidTransitionError(CostLedgerError):
    """A step is in a state that does not permit the requested transition."""


class LedgerReconciliationError(CostLedgerError):
    """The ledger's balances do not match its holds and settlements."""


def to_cents(value: AmountLike, *, name: str = "amount") -> Decimal:
    """Return ``value`` as a non-negative Decimal quantized to cents.

    Accepts ``Decimal``, ``int`` and ``str``. Rejects ``float``, ``bool``,
    non-finite values and negative values.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise InvalidAmountError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, str)):
        try:
            dec = Decimal(value)
        except (InvalidOperation, ValueError) as exc:
            raise InvalidAmountError(f"{name} is not a valid decimal: {value!r}") from exc
    else:
        raise InvalidAmountError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not dec.is_finite():
        raise InvalidAmountError(f"{name} must be finite: {value!r}")
    if dec < 0:
        raise InvalidAmountError(f"{name} must not be negative: {value!r}")
    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a workflow ledger."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def to_dict(self) -> Dict[str, str]:
        """Return a plain mapping with fixed-point string amounts."""
        return {
            "cap_usd": str(self.cap_usd),
            "reserved_usd": str(self.reserved_usd),
            "settled_usd": str(self.settled_usd),
            "available_usd": str(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger event."""

    seq: int
    action: str
    step_id: str
    amount_usd: Decimal
    released_usd: Decimal
    available_usd: Decimal


@dataclass
class _Step:
    state: str  # "held", "settled" or "released"
    hold_usd: Decimal
    charged_usd: Decimal = ZERO


class CostLedger:
    """Reservation-hold cost ledger for one multi-step workflow."""

    def __init__(self, workflow_cap_usd: AmountLike) -> None:
        self._cap = to_cents(workflow_cap_usd, name="workflow_cap_usd")
        self._steps: Dict[str, _Step] = {}
        self._reserved = ZERO
        self._settled = ZERO
        self._log: List[AuditEntry] = []
        self._record("open", "", ZERO, ZERO)

    # ------------------------------------------------------------------
    # internal helpers

    def _available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount_usd=amount,
                released_usd=released,
                available_usd=self._available(),
            )
        )

    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id.strip():
            raise CostLedgerError("step_id must be a non-empty string")

    # ------------------------------------------------------------------
    # transitions

    def reserve(self, step_id: str, amount_usd: AmountLike) -> Decimal:
        """Place a reservation hold for ``step_id`` and return the held amount."""
        self._check_step_id(step_id)
        amount = to_cents(amount_usd, name="amount_usd")
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} already has a reservation")
        if amount > self._available():
            raise OverBudgetError(
                f"reserving {amount} for {step_id!r} exceeds available "
                f"{self._available()} under cap {self._cap}"
            )
        self._steps[step_id] = _Step(state="held", hold_usd=amount)
        self._reserved += amount
        self._record("reserve", step_id, amount, ZERO)
        return amount

    def settle(self, step_id: str, actual_usd: AmountLike) -> Decimal:
        """Settle a held step with its actual charge.

        The unused part of the hold is released back to the available
        balance. Returns the released remainder.
        """
        self._check_step_id(step_id)
        actual = to_cents(actual_usd, name="actual_usd")
        step = self._steps.get(step_id)
        if step is None:
            raise UnreservedStepError(f"step {step_id!r} has no reservation")
        if step.state != "held":
            raise InvalidTransitionError(f"step {step_id!r} is {step.state}, cannot settle")
        if actual > step.hold_usd:
            raise OverBudgetError(
                f"actual {actual} for {step_id!r} exceeds its hold {step.hold_usd}"
            )
        released = step.hold_usd - actual
        self._reserved -= step.hold_usd
        self._settled += actual
        step.state = "settled"
        step.charged_usd = actual
        self._record("settle", step_id, actual, released)
        return released

    def release(self, step_id: str) -> Decimal:
        """Cancel a held step without charge and return the released hold."""
        self._check_step_id(step_id)
        step = self._steps.get(step_id)
        if step is None:
            raise UnreservedStepError(f"step {step_id!r} has no reservation")
        if step.state != "held":
            raise InvalidTransitionError(f"step {step_id!r} is {step.state}, cannot release")
        released = step.hold_usd
        self._reserved -= released
        step.state = "released"
        self._record("release", step_id, ZERO, released)
        return released

    # ------------------------------------------------------------------
    # reporting

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available balances."""
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=self._reserved,
            settled_usd=self._settled,
            available_usd=self._available(),
        )

    def audit_log(self) -> List[AuditEntry]:
        """Return a copy of the ordered audit entries."""
        return list(self._log)

    def reconcile(self) -> BalanceSnapshot:
        """Recompute balances from per-step state and verify the books.

        Raises :class:`LedgerReconciliationError` on any mismatch.
        """
        held = sum((s.hold_usd for s in self._steps.values() if s.state == "held"), ZERO)
        settled = sum((s.charged_usd for s in self._steps.values() if s.state == "settled"), ZERO)
        if held != self._reserved:
            raise LedgerReconciliationError(f"reserved {self._reserved} != holds {held}")
        if settled != self._settled:
            raise LedgerReconciliationError(f"settled {self._settled} != charges {settled}")
        if self._cap != self._reserved + self._settled + self._available():
            raise LedgerReconciliationError("cap != reserved + settled + available")
        if self._available() < ZERO:
            raise LedgerReconciliationError("available balance is negative")
        return self.snapshot()
