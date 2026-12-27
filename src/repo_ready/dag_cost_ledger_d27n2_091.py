"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget cap.  Each step first
places a *hold* (reservation) for its expected cost, then is either *settled*
with its actual charge or *released* without a charge.

Model
-----
* ``reserved``  - sum of holds that are still open.
* ``settled``   - sum of actual charges recorded by settlements.
* ``available`` - ``cap - reserved - settled``; never negative.

Settling a step with charge ``C`` against hold ``H``:

* ``C < H``  - the remainder ``H - C`` is refunded (counted as released).
* ``C == H`` - nothing is refunded.
* ``C > H``  - the excess ``C - H`` is accepted only if ``available`` covers
  it; the excess is tracked in ``excess_total``.

Reconciliation holds after every step::

    holds_total + excess_total == settled_total + released_total + reserved

where ``holds_total`` is the sum of every hold ever placed.

Rules
-----
* Amounts may be ``Decimal``, ``int`` or ``str``; floats and bools are refused.
* The sign is checked on the raw value *before* rounding, so a negative value
  such as ``-0.004`` is rejected rather than rounded to ``-0.00``.
* Accepted amounts are rounded half-up to cents.  Reconciliation is exact.
* Every step id can be reserved only once; after settlement or release it
  cannot be reserved again.
* Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedgerError",
    "DuplicateStepError",
    "InsufficientBudgetError",
    "InvalidAmountError",
    "InvalidTransitionError",
    "Reconciliation",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class DagCostLedgerError(ValueError):
    """Base class for all ledger errors."""


class InvalidAmountError(DagCostLedgerError):
    """An amount is not a finite, non-negative, representable money value."""


class InsufficientBudgetError(DagCostLedgerError):
    """A reservation or excess charge would exceed the workflow cap."""


class DuplicateStepError(DagCostLedgerError):
    """A step id was already reserved in this ledger."""


class InvalidTransitionError(DagCostLedgerError):
    """A settle or release was requested for a step with no open hold."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time.  All values are cent-quantized Decimals."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ledger event.  ``sequence`` starts at 1 and increases by 1 per entry."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    excess: Decimal
    released: Decimal


@dataclass(frozen=True)
class Reconciliation:
    """Totals used to verify the ledger identity."""

    holds_total: Decimal
    excess_total: Decimal
    settled_total: Decimal
    released_total: Decimal
    reserved: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds_total + self.excess_total == (
            self.settled_total + self.released_total + self.reserved
        )


def _money(name: str, value: object) -> Decimal:
    """Validate ``value`` and return it rounded half-up to cents.

    The sign is checked on the unrounded value so that small negatives such as
    ``-0.004`` are rejected instead of becoming ``-0.00``.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(
            f"{name} must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        raise InvalidAmountError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise InvalidAmountError(f"{name} must be finite")
    if number < 0:
        raise InvalidAmountError(f"{name} must not be negative")
    try:
        rounded = number.quantize(_CENTS, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise InvalidAmountError(f"{name} is too large to represent") from None
    # Adding zero turns a rounded negative zero into a plain zero.
    return rounded + _ZERO


class WorkflowCostLedger:
    """Budget ledger for one workflow.  See the module docstring for the rules."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _money("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}  # open holds, step_id -> amount
        self._seen: set[str] = set()  # every step id ever reserved
        self._reserved = _ZERO
        self._settled = _ZERO
        self._holds_total = _ZERO
        self._excess_total = _ZERO
        self._released_total = _ZERO
        self._audit: list[AuditEntry] = []

    # -- queries -----------------------------------------------------------

    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def reserved(self) -> Decimal:
        return self._reserved

    @property
    def settled(self) -> Decimal:
        return self._settled

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def open_holds(self) -> dict[str, Decimal]:
        """Return open holds ordered by reservation order."""
        return dict(self._holds)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self.available,
        )

    def reconcile(self) -> Reconciliation:
        return Reconciliation(
            holds_total=self._holds_total,
            excess_total=self._excess_total,
            settled_total=self._settled,
            released_total=self._released_total,
            reserved=self._reserved,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    # -- transitions -------------------------------------------------------

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold for ``step_id``.  Returns the rounded hold amount."""
        step = _step_id(step_id)
        hold = _money("amount", amount)
        if step in self._seen:
            raise DuplicateStepError(f"step {step!r} already has a reservation")
        if hold > self.available:
            raise InsufficientBudgetError(
                f"hold {hold} for step {step!r} exceeds available {self.available}"
            )
        self._seen.add(step)
        self._holds[step] = hold
        self._reserved += hold
        self._holds_total += hold
        self._record("reserve", step, hold, _ZERO, _ZERO)
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Settle an open hold with its actual charge.

        Returns the amount released back to the budget (``0.00`` when the
        charge equals or exceeds the hold).
        """
        step = _step_id(step_id)
        charge = _money("actual", actual)
        hold = self._require_hold(step, "settle")
        excess = _ZERO
        released = _ZERO
        if charge > hold:
            excess = charge - hold
            if excess > self.available:
                raise InsufficientBudgetError(
                    f"charge {charge} for step {step!r} exceeds hold {hold} by {excess}, "
                    f"but only {self.available} is free"
                )
        else:
            released = hold - charge
        del self._holds[step]
        self._reserved -= hold
        self._settled += charge
        self._excess_total += excess
        self._released_total += released
        self._record("settle", step, charge, excess, released)
        return released

    def release(self, step_id: str) -> Decimal:
        """Cancel an open hold without a charge.  Returns the released amount."""
        step = _step_id(step_id)
        hold = self._require_hold(step, "release")
        del self._holds[step]
        self._reserved -= hold
        self._released_total += hold
        self._record("release", step, hold, _ZERO, hold)
        return hold

    # -- helpers -----------------------------------------------------------

    def _require_hold(self, step: str, action: str) -> Decimal:
        if step not in self._holds:
            raise InvalidTransitionError(f"cannot {action} step {step!r}: no open reservation")
        return self._holds[step]

    def _record(
        self, action: str, step: str, amount: Decimal, excess: Decimal, released: Decimal
    ) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step,
                amount=amount,
                excess=excess,
                released=released,
            )
        )


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DagCostLedgerError("step_id must be a non-empty string")
    return value
