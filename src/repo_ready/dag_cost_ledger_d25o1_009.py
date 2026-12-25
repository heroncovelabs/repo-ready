"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap in USD.  Each step reserves a hold before it runs
and is settled with its actual cost afterwards.  Holds and charges are kept in
:class:`decimal.Decimal` and rounded half-up to whole cents on entry, so every
balance is exact and reproducible.

Model
-----
``available = cap - open_holds - settled``

Step transitions::

    reserve(step, hold)        open hold of ``hold``          (refused if over cap)
    settle(step, actual)       actual <= hold: settled += actual, released += hold - actual
                               actual >  hold: excess = actual - hold, accepted only if the
                               free budget covers it; settled += actual
    release(step)              cancel an open hold: released += hold

A charge above its hold is therefore accepted only when the workflow still has
free budget for the excess; otherwise it is refused and the ledger is unchanged.
Accepted excesses are counted in ``total_excess`` so reconciliation holds::

    total_holds + total_excess == total_settled + total_released + open_holds

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "DuplicateReservationError",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationResult",
    "UnknownStepError",
]

_CENTS = Decimal("0.01")
_OPEN = "open"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(Exception):
    """Base class for every refused ledger operation."""


class InvalidAmountError(LedgerError, ValueError):
    """An amount is not a finite, non-negative decimal value."""


class OverBudgetError(LedgerError):
    """An operation would commit more than the workflow cap allows."""


class DuplicateReservationError(LedgerError):
    """A step that already has a reservation was reserved again."""


class UnknownStepError(LedgerError):
    """A step was referenced that has never been reserved."""


class InvalidTransitionError(LedgerError):
    """A step transition is not allowed from the step's current state."""


def _to_cents(name: str, value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(
            f"{name} must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        raise InvalidAmountError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise InvalidAmountError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise InvalidAmountError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time workflow balances, all in USD cents precision."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition, in the order it was applied."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal = Decimal("0.00")
    excess: Decimal = Decimal("0.00")


@dataclass(frozen=True)
class ReconciliationResult:
    """Ledger totals and whether ``holds + excess`` equals ``settled + released + open``."""

    total_holds: Decimal
    total_excess: Decimal
    total_settled: Decimal
    total_released: Decimal
    open_holds: Decimal
    balanced: bool


@dataclass
class _Step:
    hold: Decimal
    state: str = _OPEN
    settled: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")
    excess: Decimal = Decimal("0.00")


@dataclass
class CostLedger:
    """Workflow cost ledger enforcing ``workflow_cap_usd`` over reservation holds."""

    workflow_cap_usd: object
    _cap: Decimal = field(init=False, repr=False)
    _steps: dict[str, _Step] = field(init=False, default_factory=dict, repr=False)
    _log: list[AuditEntry] = field(init=False, default_factory=list, repr=False)
    _total_holds: Decimal = field(init=False, default=Decimal("0.00"), repr=False)
    _total_excess: Decimal = field(init=False, default=Decimal("0.00"), repr=False)
    _total_settled: Decimal = field(init=False, default=Decimal("0.00"), repr=False)
    _total_released: Decimal = field(init=False, default=Decimal("0.00"), repr=False)

    def __post_init__(self) -> None:
        self._cap = _to_cents("workflow_cap_usd", self.workflow_cap_usd)

    # ----- derived balances -------------------------------------------------

    def _open_holds(self) -> Decimal:
        total = Decimal("0.00")
        for step in self._steps.values():
            if step.state == _OPEN:
                total += step.hold
        return total

    def _available(self) -> Decimal:
        return self._cap - self._open_holds() - self._total_settled

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, open holds, settled charges and free budget."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._open_holds(),
            settled=self._total_settled,
            available=self._available(),
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Ordered audit entries for every successful transition."""
        return tuple(self._log)

    def state_of(self, step_id: str) -> str:
        """Return ``open``, ``settled`` or ``released`` for a reserved step."""
        return self._require_step(step_id).state

    # ----- transitions ------------------------------------------------------

    def _require_step(self, step_id: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise UnknownStepError(f"step {step_id!r} has no reservation")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal,
                released: Decimal = Decimal("0.00"),
                excess: Decimal = Decimal("0.00")) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                excess=excess,
            )
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Open a hold of ``amount`` for a new step, refusing if it exceeds free budget."""
        if not isinstance(step_id, str) or not step_id:
            raise InvalidAmountError("step_id must be a non-empty string")
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        if hold > self._available():
            raise OverBudgetError(
                f"hold {hold} for step {step_id!r} exceeds available {self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._total_holds += hold
        self._record("reserve", step_id, hold)
        return self.snapshot()

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Settle an open hold with the actual cost, releasing any unused remainder.

        A charge above the hold is accepted only if the free budget (cap minus
        the other open holds and settled charges) covers the excess.
        """
        step = self._require_step(step_id)
        if step.state != _OPEN:
            raise InvalidTransitionError(f"step {step_id!r} is already {step.state}")
        charge = _to_cents("actual", actual)
        if charge > step.hold:
            excess = charge - step.hold
            free = self._available()
            if excess > free:
                raise OverBudgetError(
                    f"charge {charge} for step {step_id!r} exceeds hold {step.hold} "
                    f"by {excess}, free budget is {free}"
                )
            released = Decimal("0.00")
        else:
            excess = Decimal("0.00")
            released = step.hold - charge
        step.state = _SETTLED
        step.settled = charge
        step.released = released
        step.excess = excess
        self._total_settled += charge
        self._total_released += released
        self._total_excess += excess
        self._record("settle", step_id, charge, released=released, excess=excess)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel an open hold without charging, returning it to the free budget."""
        step = self._require_step(step_id)
        if step.state != _OPEN:
            raise InvalidTransitionError(f"step {step_id!r} is already {step.state}")
        step.state = _RELEASED
        step.released = step.hold
        self._total_released += step.hold
        self._record("release", step_id, step.hold, released=step.hold)
        return self.snapshot()

    # ----- reconciliation ---------------------------------------------------

    def reconcile(self) -> ReconciliationResult:
        """Check ``holds + excess == settled + released + open holds`` exactly."""
        open_holds = self._open_holds()
        left = self._total_holds + self._total_excess
        right = self._total_settled + self._total_released + open_holds
        return ReconciliationResult(
            total_holds=self._total_holds,
            total_excess=self._total_excess,
            total_settled=self._total_settled,
            total_released=self._total_released,
            open_holds=open_holds,
            balanced=left == right,
        )
