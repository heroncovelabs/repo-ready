"""Exact-Decimal cost ledger for multi-step workflows.

:class:`WorkflowCostLedger` tracks a workflow budget cap, a reservation hold
per step, the actual charge settled for each step and the remainder released
back to the budget.  All money is :class:`decimal.Decimal` quantized to whole
cents with ``ROUND_HALF_UP``; floats are refused so no binary rounding creeps in.

Rules:

- ``reserve(step, amount)`` places a hold.  A step may be reserved only once
  (a settled or released step counts as reserved too), and the total of holds
  plus settled charges may never exceed the cap.
- ``settle(step, actual)`` converts a hold into a settled charge.  Settling for
  less than the hold refunds the difference as a released remainder.  Settling
  for more than the hold is allowed only while the cap still holds.
- ``release(step)`` cancels a hold and returns its full amount to the budget.
- Only a step that currently holds a reservation can be settled or released.

Every successful action appends an :class:`AuditEntry` with a sequence number,
so the audit log is ordered and deterministic.  :meth:`WorkflowCostLedger.snapshot`
returns cap, reserved, settled and available amounts.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "WorkflowCostLedger",
    "parse_amount",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for all ledger errors."""


class InvalidAmountError(LedgerError):
    """An amount or cap is malformed, non-finite or negative."""


class OverBudgetError(LedgerError):
    """An action would push committed cost past the workflow cap."""


class InvalidTransitionError(LedgerError):
    """A step action is not allowed in the step's current state."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position at one point in time; all fields are cent Decimals."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the snapshot with fixed-point string values, in key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ledger action; ``available`` is the budget left after the action."""

    sequence: int
    action: str
    step: str
    amount: Decimal
    available: Decimal


def parse_amount(value: object, field: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded to whole cents.

    Accepts :class:`Decimal`, ``int`` and ``str``.  Floats, booleans, empty or
    malformed strings, non-finite values and negative values are refused.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(
            f"{field} must be a Decimal, int or str, got {type(value).__name__}"
        )
    text = value.strip() if isinstance(value, str) else value
    try:
        raw = Decimal(text)
    except (InvalidOperation, ValueError):
        raise InvalidAmountError(f"{field} is not a decimal number: {value!r}") from None
    if not raw.is_finite():
        raise InvalidAmountError(f"{field} must be finite: {value!r}")
    if raw < 0:
        raise InvalidAmountError(f"{field} must not be negative: {value!r}")
    try:
        return raw.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise InvalidAmountError(f"{field} is too large: {value!r}") from None


def _step_name(step: object) -> str:
    if not isinstance(step, str) or not step.strip():
        raise InvalidTransitionError(f"step name must be a non-empty string, got {step!r}")
    return step.strip()


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds and settlements."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = parse_amount(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled_charges: dict[str, Decimal] = {}
        self._released = ZERO
        self._reserved = ZERO
        self._settled = ZERO
        self._log: list[AuditEntry] = []

    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    @property
    def released_total(self) -> Decimal:
        """Sum of all remainders and cancelled holds returned to the budget."""
        return self._released

    @property
    def holds(self) -> dict[str, Decimal]:
        """Copy of the active holds, keyed by step name in sorted order."""
        return {name: self._holds[name] for name in sorted(self._holds)}

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self.available,
        )

    def reserve(self, step: str, amount: object) -> Decimal:
        """Place a hold of ``amount`` for ``step`` and return the held amount."""
        name = _step_name(step)
        hold = parse_amount(amount)
        if name in self._holds or name in self._settled_charges or name in self._released_steps():
            raise InvalidTransitionError(f"step {name!r} is already reserved")
        if self._reserved + self._settled + hold > self._cap:
            raise OverBudgetError(
                f"reserving {hold} for {name!r} exceeds the cap; available is {self.available}"
            )
        self._holds[name] = hold
        self._reserved += hold
        self._record("reserve", name, hold)
        return hold

    def settle(self, step: str, actual: object) -> Decimal:
        """Settle ``step`` at ``actual`` and return the released remainder.

        The remainder is ``hold - actual`` when the actual cost is below the hold,
        otherwise zero.  Raises :class:`OverBudgetError` when a larger actual cost
        would push committed cost past the cap.
        """
        name = _step_name(step)
        if name not in self._holds:
            raise InvalidTransitionError(f"step {name!r} has no reservation to settle")
        charge = parse_amount(actual, "actual")
        hold = self._holds[name]
        others_reserved = self._reserved - hold
        if others_reserved + self._settled + charge > self._cap:
            raise OverBudgetError(
                f"settling {charge} for {name!r} exceeds the cap"
            )
        released = hold - charge if charge < hold else ZERO
        del self._holds[name]
        self._reserved = others_reserved
        self._settled += charge
        self._settled_charges[name] = charge
        self._released += released
        self._record("settle", name, charge)
        return released

    def release(self, step: str) -> Decimal:
        """Cancel the hold on ``step`` and return the released amount."""
        name = _step_name(step)
        if name not in self._holds:
            raise InvalidTransitionError(f"step {name!r} has no reservation to release")
        hold = self._holds.pop(name)
        self._reserved -= hold
        self._released += hold
        self._record("release", name, hold)
        return hold

    def _released_steps(self) -> set[str]:
        return {entry.step for entry in self._log if entry.action == "release"}

    def _record(self, action: str, step: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step=step,
                amount=amount,
                available=self.available,
            )
        )
