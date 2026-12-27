"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces one workflow budget cap.  Each step
first reserves a hold, then is either settled with its actual charge or
released without charge.

Rules
-----
* Amounts are :class:`decimal.Decimal` (``int`` and ``str`` are accepted and
  converted; ``float`` and ``bool`` are rejected).  Every amount is rounded
  half-up to whole cents.  Negative and non-finite amounts are refused.
* ``reserve`` refuses a hold that exceeds the available budget.
* ``settle`` with a charge at or below the hold releases the remainder.
* ``settle`` with a charge above the hold is accepted only when the free
  budget covers the excess (``charge - hold``).  The excess is recorded so
  that reconciliation still balances.
* ``release`` drops an open hold entirely (charge zero).
* Each step can be reserved once and closed once.  Settling or releasing an
  unknown, unreserved or already closed step is refused.

Bookkeeping
-----------
Let ``holds`` be the sum of every hold ever reserved, ``excess`` the sum of
all overages, ``settled`` the sum of all actual charges, ``released`` the sum
of all released remainders and ``on_hold`` the sum of holds still open.  Then
``reconcile()`` checks::

    holds + excess == settled + released + on_hold

Balances::

    reserved  = on_hold
    settled   = sum of actual charges
    available = cap - reserved - settled

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationReport",
    "DuplicateReservationError",
    "UnknownStepError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

OPEN = "open"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Base class for every refused ledger operation."""


class InvalidAmountError(LedgerError):
    """An amount is negative, non-finite or not a decimal value."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap allows."""


class DuplicateReservationError(LedgerError):
    """The step already has a reservation."""


class UnknownStepError(LedgerError):
    """The step has never been reserved."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that allows the requested operation."""


def _money(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(
            f"{name} must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise InvalidAmountError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise InvalidAmountError(f"{name} must be finite: {value!r}")
    if number < 0:
        raise InvalidAmountError(f"{name} must not be negative: {value!r}")
    try:
        return number.quantize(_CENTS, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise InvalidAmountError(f"{name} is too large: {value!r}") from None


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("step_id must be a non-empty string")
    return value


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a workflow ledger, in USD."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "cap_usd": str(self.cap_usd),
            "reserved_usd": str(self.reserved_usd),
            "settled_usd": str(self.settled_usd),
            "available_usd": str(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition, in the order it happened."""

    seq: int
    action: str
    step_id: str
    amount_usd: Decimal
    balance: BalanceSnapshot


@dataclass(frozen=True)
class ReconciliationReport:
    """Totals used to check ``holds + excess == settled + released + on_hold``."""

    holds_usd: Decimal
    excess_usd: Decimal
    settled_usd: Decimal
    released_usd: Decimal
    on_hold_usd: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds_usd + self.excess_usd == (
            self.settled_usd + self.released_usd + self.on_hold_usd
        )


@dataclass
class _Step:
    step_id: str
    hold: Decimal
    state: str = OPEN
    charged: Decimal = _ZERO
    excess: Decimal = _ZERO
    released: Decimal = _ZERO


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one multi-step workflow."""

    workflow_cap_usd: object
    _cap: Decimal = field(init=False)
    _steps: dict[str, _Step] = field(default_factory=dict, init=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._cap = _money("workflow_cap_usd", self.workflow_cap_usd)

    # -- derived totals -------------------------------------------------
    def _on_hold(self) -> Decimal:
        return sum(
            (s.hold for s in self._steps.values() if s.state == OPEN), _ZERO
        )

    def _settled(self) -> Decimal:
        return sum((s.charged for s in self._steps.values()), _ZERO)

    def _available(self) -> Decimal:
        return self._cap - self._on_hold() - self._settled()

    def balance(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available amounts."""
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=self._on_hold(),
            settled_usd=self._settled(),
            available_usd=self._available(),
        )

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount_usd=amount,
                balance=self.balance(),
            )
        )

    def _require_open(self, step_id: str, verb: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise UnknownStepError(f"cannot {verb} unreserved step {step_id!r}")
        if step.state != OPEN:
            raise InvalidTransitionError(
                f"cannot {verb} step {step_id!r}: already {step.state}"
            )
        return step

    # -- transitions ----------------------------------------------------
    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refused when it exceeds the free budget."""
        step_id = _step_id(step_id)
        hold = _money("amount", amount)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        if hold > self._available():
            raise OverBudgetError(
                f"hold {hold} for step {step_id!r} exceeds available "
                f"{self._available()}"
            )
        self._steps[step_id] = _Step(step_id=step_id, hold=hold)
        self._record("reserve", step_id, hold)
        return self.balance()

    def settle(self, step_id: str, charge: object) -> BalanceSnapshot:
        """Settle an open step with its actual charge.

        A charge above the hold is accepted only if the free budget covers
        the excess; the excess is then counted as spend.
        """
        step_id = _step_id(step_id)
        actual = _money("charge", charge)
        step = self._require_open(step_id, "settle")
        if actual <= step.hold:
            step.released = step.hold - actual
            step.excess = _ZERO
        else:
            excess = actual - step.hold
            # The step's own hold is already counted in the available budget,
            # so the excess must fit in what remains.
            if excess > self._available():
                raise OverBudgetError(
                    f"charge {actual} for step {step_id!r} exceeds hold "
                    f"{step.hold} by {excess}, more than available "
                    f"{self._available()}"
                )
            step.released = _ZERO
            step.excess = excess
        step.charged = actual
        step.state = SETTLED
        self._record("settle", step_id, actual)
        return self.balance()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Release an open hold without any charge."""
        step_id = _step_id(step_id)
        step = self._require_open(step_id, "release")
        step.released = step.hold
        step.state = RELEASED
        self._record("release", step_id, step.hold)
        return self.balance()

    # -- reporting ------------------------------------------------------
    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reconcile(self) -> ReconciliationReport:
        """Return the reconciliation totals; check ``.balanced``."""
        steps = self._steps.values()
        return ReconciliationReport(
            holds_usd=sum((s.hold for s in steps), _ZERO),
            excess_usd=sum((s.excess for s in steps), _ZERO),
            settled_usd=self._settled(),
            released_usd=sum((s.released for s in steps), _ZERO),
            on_hold_usd=self._on_hold(),
        )

    def step_state(self, step_id: str) -> str:
        step = self._steps.get(step_id)
        if step is None:
            raise UnknownStepError(f"unknown step {step_id!r}")
        return step.state
