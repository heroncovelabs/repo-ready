"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget cap in USD.  Each step
first takes a reservation hold (:meth:`WorkflowCostLedger.reserve`), then is
settled with its actual charge (:meth:`WorkflowCostLedger.settle`), which
releases the unused remainder of the hold back to the budget.  A hold may also
be dropped entirely with :meth:`WorkflowCostLedger.release`.

All money is :class:`decimal.Decimal`; floats are refused so that no binary
rounding error can enter the books.  Amounts are rounded to whole cents with
``ROUND_HALF_UP`` on entry, so every stored value has exactly two decimal
places.

Balances:

- ``reserved``: sum of the open holds;
- ``settled``: sum of the actual charges of settled steps;
- ``available``: ``cap - reserved - settled``.

Reserved plus settled may never exceed the cap.  Every accepted operation is
appended to an ordered audit log, and :meth:`WorkflowCostLedger.reconcile`
replays that log to verify the current state.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

__all__ = [
    "ACTIONS",
    "AuditEntry",
    "BudgetExceededError",
    "DuplicateReservationError",
    "InvalidAmountError",
    "LedgerError",
    "Snapshot",
    "UnreservedStepError",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

#: Audit actions in the order they can occur.
ACTIONS = ("reserve", "settle", "release")

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for every refusal raised by the ledger."""


class InvalidAmountError(LedgerError):
    """An amount, cap or identifier is malformed, negative or out of range."""


class DuplicateReservationError(LedgerError):
    """A step already holds a reservation or has already been settled."""


class UnreservedStepError(LedgerError):
    """A settle or release names a step that has no open reservation."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the workflow cap allows."""


@dataclass(frozen=True)
class Snapshot:
    """Balances of a workflow at one point in time, all rounded to cents."""

    workflow_id: str
    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return the snapshot with every amount as an exact cent string."""
        return {
            "workflow_id": self.workflow_id,
            "cap_usd": str(self.cap_usd),
            "reserved_usd": str(self.reserved_usd),
            "settled_usd": str(self.settled_usd),
            "available_usd": str(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger operation.

    ``amount_usd`` is the hold for ``reserve``, the actual charge for
    ``settle`` and the freed hold for ``release``.  ``released_usd`` is the
    part of the hold returned to the budget: zero for ``reserve``, the unused
    remainder for ``settle`` and the whole hold for ``release``.
    """

    sequence: int
    action: str
    step_id: str
    amount_usd: Decimal
    released_usd: Decimal


def to_cents(value: AmountInput, field: str = "amount") -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents.

    Accepts :class:`Decimal`, ``int`` and ``str``.  Floats, booleans and other
    types raise :class:`TypeError`; malformed, non-finite or negative values
    raise :class:`InvalidAmountError`.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{field} must be a Decimal, int or str, got {type(value).__name__}")
    if isinstance(value, str):
        text = value.strip()
        try:
            number = Decimal(text)
        except InvalidOperation:
            raise InvalidAmountError(f"{field} is not a decimal number: {value!r}") from None
    elif isinstance(value, int):
        number = Decimal(value)
    else:
        number = value
    if not number.is_finite():
        raise InvalidAmountError(f"{field} must be finite, got {value!r}")
    if number < 0:
        raise InvalidAmountError(f"{field} must not be negative, got {value!r}")
    return number.quantize(CENT, rounding=ROUND_HALF_UP)


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise InvalidAmountError(f"step_id must be a non-empty string, got {step_id!r}")
    return step_id.strip()


class WorkflowCostLedger:
    """Budget ledger for one workflow with per-step holds and settlements."""

    def __init__(self, workflow_id: str, workflow_cap_usd: AmountInput) -> None:
        if not isinstance(workflow_id, str) or not workflow_id.strip():
            raise InvalidAmountError(f"workflow_id must be a non-empty string, got {workflow_id!r}")
        self._workflow_id = workflow_id.strip()
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._log: list[AuditEntry] = []

    @property
    def workflow_id(self) -> str:
        return self._workflow_id

    @property
    def cap_usd(self) -> Decimal:
        return self._cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Accepted operations in the order they happened."""
        return tuple(self._log)

    @property
    def released_usd(self) -> Decimal:
        """Total of every hold remainder returned to the budget so far."""
        return sum((entry.released_usd for entry in self._log), ZERO)

    def _reserved_total(self) -> Decimal:
        return sum(self._holds.values(), ZERO)

    def _settled_total(self) -> Decimal:
        return sum(self._settled.values(), ZERO)

    def snapshot(self) -> Snapshot:
        """Return the current cap, reserved, settled and available balances."""
        reserved = self._reserved_total()
        settled = self._settled_total()
        return Snapshot(
            workflow_id=self._workflow_id,
            cap_usd=self._cap,
            reserved_usd=reserved,
            settled_usd=settled,
            available_usd=self._cap - reserved - settled,
        )

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount_usd=amount,
                released_usd=released,
            )
        )

    def reserve(self, step_id: str, amount_usd: AmountInput) -> Snapshot:
        """Open a hold of ``amount_usd`` for ``step_id``.

        Raises :class:`InvalidAmountError` for a bad id or a non-positive
        amount, :class:`DuplicateReservationError` if the step already holds or
        settled a reservation, and :class:`BudgetExceededError` if the hold
        would push reserved plus settled past the cap.
        """
        step = _check_step_id(step_id)
        amount = to_cents(amount_usd, "amount_usd")
        if amount <= 0:
            raise InvalidAmountError(f"reservation for {step!r} must be positive")
        if step in self._holds or step in self._settled:
            raise DuplicateReservationError(f"step {step!r} already has a reservation")
        committed = self._reserved_total() + self._settled_total()
        if committed + amount > self._cap:
            raise BudgetExceededError(
                f"reserving {amount} for {step!r} exceeds cap {self._cap} "
                f"(already committed {committed})"
            )
        self._holds[step] = amount
        self._record("reserve", step, amount, ZERO)
        return self.snapshot()

    def settle(self, step_id: str, actual_usd: AmountInput) -> Snapshot:
        """Settle the open hold of ``step_id`` with its actual charge.

        The unused remainder of the hold is released back to the budget, so a
        charge smaller than the hold is a partial refund.  Raises
        :class:`UnreservedStepError` if the step has no open hold and
        :class:`BudgetExceededError` if the actual charge exceeds the hold.
        """
        step = _check_step_id(step_id)
        actual = to_cents(actual_usd, "actual_usd")
        held = self._holds.get(step)
        if held is None:
            raise UnreservedStepError(f"step {step!r} has no open reservation to settle")
        if actual > held:
            raise BudgetExceededError(f"actual {actual} for {step!r} exceeds its hold {held}")
        del self._holds[step]
        self._settled[step] = actual
        self._record("settle", step, actual, held - actual)
        return self.snapshot()

    def release(self, step_id: str) -> Snapshot:
        """Drop the open hold of ``step_id`` in full, freeing its amount.

        Raises :class:`UnreservedStepError` if the step has no open hold.
        """
        step = _check_step_id(step_id)
        held = self._holds.pop(step, None)
        if held is None:
            raise UnreservedStepError(f"step {step!r} has no open reservation to release")
        self._record("release", step, held, held)
        return self.snapshot()

    def reconcile(self) -> Snapshot:
        """Replay the audit log and verify it matches the live holds and settlements.

        Returns the replayed snapshot.  Raises :class:`LedgerError` if the log
        does not reproduce the current state.
        """
        holds: dict[str, Decimal] = {}
        settled: dict[str, Decimal] = {}
        for entry in self._log:
            if entry.action == "reserve":
                holds[entry.step_id] = entry.amount_usd
            elif entry.action == "settle":
                holds.pop(entry.step_id, None)
                settled[entry.step_id] = entry.amount_usd
            elif entry.action == "release":
                holds.pop(entry.step_id, None)
            else:
                raise LedgerError(f"unknown audit action {entry.action!r}")
        if holds != self._holds or settled != self._settled:
            raise LedgerError("audit log does not reproduce the ledger state")
        reserved = sum(holds.values(), ZERO)
        settled_sum = sum(settled.values(), ZERO)
        return Snapshot(
            workflow_id=self._workflow_id,
            cap_usd=self._cap,
            reserved_usd=reserved,
            settled_usd=settled_sum,
            available_usd=self._cap - reserved - settled_sum,
        )
