"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` is created with a ``workflow_cap_usd`` budget.
Each step reserves a hold with :meth:`WorkflowCostLedger.reserve`, then either:

- :meth:`WorkflowCostLedger.settle` records the actual charge.  The part of the
  hold that was not charged (``reserved - actual``) is released back to the
  budget as a partial refund; or
- :meth:`WorkflowCostLedger.release` drops the whole hold without a charge.

All money is :class:`decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``.  ``float`` inputs are refused so no binary rounding can leak
in.  Commitments (open holds plus settled charges) may never exceed the cap.

:meth:`WorkflowCostLedger.snapshot` returns ``cap``, ``reserved`` (open holds),
``settled`` (actual charges) and ``available`` (``cap - reserved - settled``).
Every successful operation appends one :class:`LedgerEntry` to the ordered
``audit_log``; refused operations leave the ledger unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "CENT",
    "DuplicateStepError",
    "InvalidTransitionError",
    "LedgerEntry",
    "LedgerError",
    "OverBudgetError",
    "BalanceSnapshot",
    "StepHold",
    "UnreservedStepError",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")

#: Hold states.
RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Base class for every refused ledger operation."""


class OverBudgetError(LedgerError):
    """An amount would push commitments past the workflow cap, or exceed a hold."""


class DuplicateStepError(LedgerError):
    """A step already has a reservation (in any state)."""


class UnreservedStepError(LedgerError):
    """The step has no reservation in the ledger."""


class InvalidTransitionError(LedgerError):
    """The step's hold is not in a state that allows the requested operation."""


def to_cents(value: object, field_name: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative-or-negative Decimal rounded to cents.

    Accepts ``int``, ``str`` (decimal notation) and ``Decimal``.  ``bool``,
    ``float`` and anything else are refused, as are non-finite values.
    Rounding is ``ROUND_HALF_UP`` to two places (``0.005`` becomes ``0.01``).
    """
    if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
        raise ValueError(f"{field_name} must be a Decimal, int or str, got {value!r}")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{field_name} must not be empty")
        try:
            number = Decimal(text)
        except InvalidOperation:
            raise ValueError(f"{field_name} is not a decimal number: {value!r}") from None
    else:
        number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    try:
        return number.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise ValueError(f"{field_name} is too large: {value!r}") from None


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"step_id must be a non-empty string, got {value!r}")
    return value.strip()


@dataclass(frozen=True)
class StepHold:
    """The state of one step's reservation.

    ``settled`` is the actual charge (``None`` until settled); ``released`` is
    the amount returned to the budget (the refund on settlement, or the whole
    hold when released without a charge), ``None`` while still reserved.
    """

    step_id: str
    reserved: Decimal
    state: str
    settled: Decimal | None = None
    released: Decimal | None = None


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position: ``available == cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class LedgerEntry:
    """One audit record; ``amount`` is the hold, actual charge or released hold."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    refunded: Decimal
    available_after: Decimal


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow; see the module docstring for the rules."""

    workflow_cap_usd: Decimal | int | str
    _cap: Decimal = field(init=False, repr=False)
    _holds: dict[str, StepHold] = field(default_factory=dict, init=False, repr=False)
    _log: list[LedgerEntry] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        cap = to_cents(self.workflow_cap_usd, "workflow_cap_usd")
        if cap < 0:
            raise ValueError(f"workflow_cap_usd must not be negative, got {cap}")
        self._cap = cap

    @property
    def audit_log(self) -> tuple[LedgerEntry, ...]:
        """All successful operations, in the order they happened."""
        return tuple(self._log)

    def hold(self, step_id: str) -> StepHold:
        """Return the hold of ``step_id``; raises :class:`UnreservedStepError` if none."""
        key = _step_id(step_id)
        if key not in self._holds:
            raise UnreservedStepError(f"step {key!r} has no reservation")
        return self._holds[key]

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, open holds, settled charges and available budget."""
        reserved = sum(
            (h.reserved for h in self._holds.values() if h.state == RESERVED), Decimal("0.00")
        )
        settled = sum(
            (h.settled for h in self._holds.values() if h.state == SETTLED), Decimal("0.00")
        )
        available = self._cap - reserved - settled
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved.quantize(CENT),
            settled=settled.quantize(CENT),
            available=available.quantize(CENT),
        )

    def _record(self, action: str, step: str, amount: Decimal, refunded: Decimal) -> LedgerEntry:
        entry = LedgerEntry(
            seq=len(self._log) + 1,
            action=action,
            step_id=step,
            amount=amount,
            refunded=refunded,
            available_after=self.snapshot().available,
        )
        self._log.append(entry)
        return entry

    def reserve(self, step_id: str, amount: object) -> StepHold:
        """Hold ``amount`` for a new step.

        Raises :class:`DuplicateStepError` if the step already has a hold, and
        :class:`OverBudgetError` if the hold would exceed the available budget.
        """
        key = _step_id(step_id)
        value = to_cents(amount, "amount")
        if value < 0:
            raise ValueError(f"reservation amount must not be negative, got {value}")
        if key in self._holds:
            raise DuplicateStepError(f"step {key!r} is already reserved")
        if value > self.snapshot().available:
            raise OverBudgetError(
                f"reserving {value} for {key!r} exceeds available budget "
                f"{self.snapshot().available}"
            )
        hold = StepHold(step_id=key, reserved=value, state=RESERVED)
        self._holds[key] = hold
        self._record("reserve", key, value, Decimal("0.00"))
        return hold

    def settle(self, step_id: str, actual: object) -> StepHold:
        """Charge ``actual`` against the hold of ``step_id``.

        The unused part of the hold is released (partial refund).  Raises
        :class:`UnreservedStepError` for an unknown step,
        :class:`InvalidTransitionError` if the hold is not open, and
        :class:`OverBudgetError` if ``actual`` exceeds the hold.
        """
        key = _step_id(step_id)
        charge = to_cents(actual, "actual")
        if charge < 0:
            raise ValueError(f"settled amount must not be negative, got {charge}")
        current = self.hold(key)
        if current.state != RESERVED:
            raise InvalidTransitionError(f"step {key!r} cannot be settled from {current.state}")
        if charge > current.reserved:
            raise OverBudgetError(
                f"settled amount {charge} for {key!r} exceeds its hold {current.reserved}"
            )
        refund = current.reserved - charge
        done = StepHold(
            step_id=key,
            reserved=current.reserved,
            state=SETTLED,
            settled=charge,
            released=refund,
        )
        self._holds[key] = done
        self._record("settle", key, charge, refund)
        return done

    def release(self, step_id: str) -> StepHold:
        """Drop the open hold of ``step_id`` without any charge.

        Raises :class:`UnreservedStepError` for an unknown step and
        :class:`InvalidTransitionError` if the hold is not open.
        """
        key = _step_id(step_id)
        current = self.hold(key)
        if current.state != RESERVED:
            raise InvalidTransitionError(f"step {key!r} cannot be released from {current.state}")
        done = StepHold(
            step_id=key,
            reserved=current.reserved,
            state=RELEASED,
            settled=None,
            released=current.reserved,
        )
        self._holds[key] = done
        self._record("release", key, current.reserved, current.reserved)
        return done
