"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Pure standard library.  :class:`WorkflowCostLedger` tracks a workflow budget
cap in USD and, per step, a reservation hold, the settled actual charge and
the refunded remainder that is released back to the budget.

Rules:

- All money is :class:`decimal.Decimal`, quantized to whole cents with
  ``ROUND_HALF_UP``. ``float`` inputs are rejected so no binary rounding
  leaks in. Accepted inputs are ``Decimal``, ``int`` and ``str``.
- ``reserve(step, amount)`` places a hold. Negative amounts, duplicate
  reservations for a step and holds that would push committed money
  (reserved plus settled) past ``workflow_cap_usd`` are refused.
- ``settle(step, actual)`` charges the actual cost against an open hold. The
  difference ``hold - actual`` is refunded and becomes available again. The
  actual cost may not exceed the hold. Settling an unreserved or already
  settled step is an invalid transition.
- ``release(step)`` cancels an open hold entirely.
- ``snapshot()`` returns deterministic balances (``cap``, ``reserved``,
  ``settled``, ``available``) as cent-quantized strings.
- ``audit_log`` is an ordered tuple of :class:`AuditEntry` records.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "CostLedgerError",
    "InvalidTransitionError",
    "OverBudgetError",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")


class CostLedgerError(ValueError):
    """Base class for ledger rejections."""


class OverBudgetError(CostLedgerError):
    """A hold or settlement would exceed the workflow cap or its hold."""


class InvalidTransitionError(CostLedgerError):
    """A step operation is not valid in the step's current state."""


@dataclass(frozen=True)
class AuditEntry:
    """One ledger event; ``seq`` starts at 1 and increases by one."""

    seq: int
    action: str
    step: str
    amount: str


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Convert ``value`` to an exact cent-quantized, non-negative-or-negative Decimal.

    Accepts ``Decimal``, ``int`` and ``str``; rounds half-up to cents.
    Raises :class:`ValueError` for floats, booleans, blank or unparsable
    strings, and non-finite values.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, int):
        amount = Decimal(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{field} must not be blank")
        try:
            amount = Decimal(text)
        except InvalidOperation:
            raise ValueError(f"{field} is not a valid decimal: {value!r}") from None
    else:
        raise ValueError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    if not amount.is_finite():
        raise ValueError(f"{field} must be finite: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _non_negative(value: object, field: str) -> Decimal:
    amount = to_cents(value, field)
    if amount < 0:
        raise ValueError(f"{field} must not be negative: {value!r}")
    return amount


def _step_name(step: object) -> str:
    if not isinstance(step, str) or not step.strip():
        raise ValueError(f"step must be a non-empty string, got {step!r}")
    return step.strip()


_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


@dataclass
class _Hold:
    hold: Decimal
    state: str
    actual: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Budget ledger for one workflow with per-step holds and settlements."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _non_negative(workflow_cap_usd, "workflow_cap_usd")
        self._steps: dict[str, _Hold] = {}
        self._log: list[AuditEntry] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def _sum(self, state: str, field: str) -> Decimal:
        total = Decimal("0.00")
        for item in self._steps.values():
            if item.state == state:
                total += item.hold if field == "hold" else item.actual
        return total

    def _reserved(self) -> Decimal:
        return self._sum(_RESERVED, "hold")

    def _settled(self) -> Decimal:
        return self._sum(_SETTLED, "actual")

    def _record(self, action: str, step: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step, str(amount)))

    def reserve(self, step: object, amount: object) -> Decimal:
        """Place a hold of ``amount`` for ``step``; returns the cent amount held.

        Raises :class:`InvalidTransitionError` for a step that already has a
        reservation, and :class:`OverBudgetError` when reserved plus settled
        money would exceed the workflow cap.
        """
        name = _step_name(step)
        hold = _non_negative(amount, "amount")
        if name in self._steps:
            raise InvalidTransitionError(f"step {name!r} is already reserved")
        committed = self._reserved() + self._settled()
        if committed + hold > self._cap:
            raise OverBudgetError(
                f"reserving {hold} for {name!r} exceeds cap {self._cap}: "
                f"committed {committed}"
            )
        self._steps[name] = _Hold(hold, _RESERVED)
        self._record("reserve", name, hold)
        return hold

    def settle(self, step: object, actual: object) -> Decimal:
        """Charge ``actual`` against the open hold of ``step``.

        The difference between the hold and ``actual`` is refunded and becomes
        available again. Returns the refunded amount. Raises
        :class:`InvalidTransitionError` if the step has no open hold and
        :class:`OverBudgetError` if ``actual`` exceeds the hold.
        """
        name = _step_name(step)
        charge = _non_negative(actual, "actual")
        item = self._steps.get(name)
        if item is None or item.state != _RESERVED:
            raise InvalidTransitionError(f"step {name!r} has no open reservation to settle")
        if charge > item.hold:
            raise OverBudgetError(
                f"actual {charge} for {name!r} exceeds its hold {item.hold}"
            )
        refund = item.hold - charge
        item.state = _SETTLED
        item.actual = charge
        self._record("settle", name, charge)
        if refund > 0:
            self._record("refund", name, refund)
        return refund

    def release(self, step: object) -> Decimal:
        """Cancel the open hold of ``step`` and return the released amount."""
        name = _step_name(step)
        item = self._steps.get(name)
        if item is None or item.state != _RESERVED:
            raise InvalidTransitionError(f"step {name!r} has no open reservation to release")
        item.state = _RELEASED
        self._record("release", name, item.hold)
        return item.hold

    def snapshot(self) -> dict[str, str]:
        """Return cap, reserved, settled and available as cent strings.

        ``available`` is ``cap - reserved - settled`` and never negative.
        """
        reserved = self._reserved()
        settled = self._settled()
        available = self._cap - reserved - settled
        return {
            "cap": str(self._cap),
            "reserved": str(reserved),
            "settled": str(settled),
            "available": str(available),
        }
