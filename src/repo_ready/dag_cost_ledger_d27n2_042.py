"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget.  Each step first
places a *hold* (reservation) against the cap, then the step is either
*settled* with its actual charge or *released* without a charge.

Money rules
-----------
* All amounts are :class:`decimal.Decimal`.  ``int`` and ``str`` inputs are
  converted exactly; ``float`` and ``bool`` are rejected.  NaN and infinities
  are rejected.
* The sign is checked on the value as given, *before* any rounding.  A value
  such as ``-0.004`` is negative and is refused; it is never rounded to
  ``-0.00`` and let through.
* Accepted amounts are rounded half-up to whole cents.

Budget rules
------------
* ``reserved + settled`` never exceeds ``workflow_cap_usd``.
* ``available = cap - reserved - settled``.
* A reservation is refused if it does not fit in ``available``.
* A settlement with ``actual <= hold`` settles the charge and releases the
  remainder ``hold - actual`` (a partial refund).
* A settlement with ``actual > hold`` (an overage) is accepted only if the
  excess fits in the free budget, i.e. ``actual - hold <= available``.  The
  excess is recorded so that reconciliation still balances.  Otherwise the
  settlement is refused and the step keeps its hold.

Reconciliation identity (always checked by :meth:`WorkflowCostLedger.reconcile`)::

    holds + excess = settled + released + still_on_hold

where ``holds`` is the sum of every hold ever placed, ``excess`` the sum of
all overages, ``settled`` the sum of all actual charges, ``released`` the sum
of all refunded remainders and ``still_on_hold`` the sum of open holds.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "DuplicateStepError",
    "LedgerError",
    "InvalidAmountError",
    "Reconciliation",
    "UnreservedStepError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError):
    """An amount, cap or step id is malformed or negative."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the workflow cap allows."""


class DuplicateStepError(LedgerError):
    """A step already has a reservation (open or closed) in this ledger."""


class UnreservedStepError(LedgerError):
    """A settle or release referred to a step that has no open hold."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balance state of the ledger, all values rounded to cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One applied ledger transition.  ``sequence`` starts at 1."""

    sequence: int
    action: str
    step_id: str | None
    amount: Decimal
    released: Decimal = _ZERO
    excess: Decimal = _ZERO


@dataclass(frozen=True)
class Reconciliation:
    """Result of :meth:`WorkflowCostLedger.reconcile`."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    still_on_hold: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.still_on_hold


@dataclass
class _Step:
    hold: Decimal
    state: str = "open"  # "open", "settled" or "released"
    charge: Decimal = _ZERO
    released: Decimal = _ZERO
    excess: Decimal = _ZERO


def _to_cents(name: str, value: object) -> Decimal:
    """Validate ``value`` as a non-negative amount and round it to cents.

    The sign is tested on the exact value before rounding.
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
        raise InvalidAmountError(f"{name} must be finite, got {value!r}")
    if number < 0:  # exact sign test, before any rounding
        raise InvalidAmountError(f"{name} must not be negative, got {value!r}")
    try:
        return number.quantize(_CENTS, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise InvalidAmountError(f"{name} has too many digits: {value!r}") from None


def _validate_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise InvalidAmountError(f"step_id must be a non-empty string, got {step_id!r}")
    return step_id


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow.  See the module docstring for rules."""

    workflow_cap_usd: Decimal | int | str
    _cap: Decimal = field(init=False)
    _steps: dict[str, _Step] = field(default_factory=dict, init=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._cap = _to_cents("workflow_cap_usd", self.workflow_cap_usd)
        self._log.append(AuditEntry(1, "open", None, self._cap))

    # -- internal helpers -------------------------------------------------

    def _sum(self, attr: str, state: str | None = None) -> Decimal:
        total = _ZERO
        for step in self._steps.values():
            if state is None or step.state == state:
                total += getattr(step, attr)
        return total

    def _reserved(self) -> Decimal:
        return self._sum("hold", "open")

    def _settled(self) -> Decimal:
        return self._sum("charge")

    def _available(self) -> Decimal:
        return self._cap - self._reserved() - self._settled()

    def _record(self, action: str, step_id: str | None, amount: Decimal,
                released: Decimal = _ZERO, excess: Decimal = _ZERO) -> AuditEntry:
        entry = AuditEntry(len(self._log) + 1, action, step_id, amount, released, excess)
        self._log.append(entry)
        return entry

    def _open_step(self, step_id: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None or step.state != "open":
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        return step

    # -- public operations ------------------------------------------------

    def reserve(self, step_id: str, amount: Decimal | int | str) -> None:
        """Place a hold of ``amount`` for ``step_id``."""
        step_id = _validate_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise DuplicateStepError(f"step {step_id!r} already has a reservation")
        if hold > self._available():
            raise BudgetExceededError(
                f"hold {hold} for step {step_id!r} exceeds available {self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: Decimal | int | str) -> None:
        """Charge ``actual`` against the open hold of ``step_id``.

        A charge below the hold releases the remainder.  A charge above the
        hold is accepted only if the excess fits in the free budget.
        """
        step_id = _validate_step_id(step_id)
        charge = _to_cents("actual", actual)
        step = self._open_step(step_id)
        released = _ZERO
        excess = _ZERO
        if charge <= step.hold:
            released = step.hold - charge
        else:
            excess = charge - step.hold
            if excess > self._available():
                raise BudgetExceededError(
                    f"charge {charge} for step {step_id!r} exceeds hold {step.hold} "
                    f"by {excess}, more than available {self._available()}"
                )
        step.state = "settled"
        step.charge = charge
        step.released = released
        step.excess = excess
        self._record("settle", step_id, charge, released, excess)

    def release(self, step_id: str) -> None:
        """Release the whole open hold of ``step_id`` without a charge."""
        step_id = _validate_step_id(step_id)
        step = self._open_step(step_id)
        step.state = "released"
        step.released = step.hold
        self._record("release", step_id, _ZERO, step.hold)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available amounts."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved(),
            settled=self._settled(),
            available=self._available(),
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Applied transitions in the order they happened."""
        return tuple(self._log)

    def reconcile(self) -> Reconciliation:
        """Compute the reconciliation totals; ``balanced`` must be True."""
        return Reconciliation(
            holds=self._sum("hold"),
            excess=self._sum("excess"),
            settled=self._settled(),
            released=self._sum("released"),
            still_on_hold=self._reserved(),
        )
