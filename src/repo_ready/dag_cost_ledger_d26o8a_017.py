"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`CostLedger` tracks one workflow budget cap (``workflow_cap_usd``).
Each step first takes a reservation hold with :meth:`CostLedger.reserve`; when
the step finishes, :meth:`CostLedger.settle` records the actual charge and
releases the unused remainder of the hold back to the budget.

All money is :class:`decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``.  ``float`` inputs are rejected so no binary rounding error
can enter the ledger.

Rules enforced:

- the cap and every amount must be non-negative decimal values;
- a step may be reserved only once, even after it has settled;
- a reservation may not push committed money (open holds plus settled
  charges) past the cap;
- only a reserved, still-open step can be settled, and its actual charge may
  not exceed its hold.

:meth:`CostLedger.snapshot` reports ``cap_usd``, ``reserved_usd`` (open holds),
``settled_usd`` (actual charges) and ``available_usd`` (cap minus both).
:meth:`CostLedger.audit_log` returns the ordered entries (``reserve``,
``settle``, ``release``), numbered from 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "CENT",
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "CostLedger",
    "DuplicateReservationError",
    "InvalidTransitionError",
    "LedgerError",
    "UnreservedStepError",
    "to_cents",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0")


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class DuplicateReservationError(LedgerError):
    """A step already holds (or held) a reservation."""


class UnreservedStepError(LedgerError):
    """A step was settled without ever being reserved."""


class InvalidTransitionError(LedgerError):
    """A step was settled again after it had already settled."""


class BudgetExceededError(LedgerError):
    """A reservation or charge would move money past the workflow cap."""


def to_cents(value: object, field: str) -> Decimal:
    """Return ``value`` as a Decimal rounded half-up to whole cents.

    Accepts ``Decimal``, ``int`` and ``str``.  Rejects ``bool``, ``float``,
    other types, non-numeric or non-finite text, and values too large to
    quantize.  Negative values are returned as-is; callers reject them.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{field} must be a Decimal, int or str, got {value!r}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
        if not amount.is_finite():
            raise LedgerError(f"{field} must be a finite amount, got {value!r}")
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise LedgerError(f"{field} is not a valid decimal amount: {value!r}") from None


def _non_negative(value: object, field: str) -> Decimal:
    amount = to_cents(value, field)
    if amount < 0:
        raise LedgerError(f"{field} must not be negative, got {amount}")
    return amount


def _step_name(step: object) -> str:
    if not isinstance(step, str) or not step.strip():
        raise LedgerError(f"step must be a non-empty string, got {step!r}")
    return step.strip()


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all exact cent Decimals."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger event; ``seq`` starts at 1."""

    seq: int
    action: str
    step: str
    amount_usd: Decimal


@dataclass
class _Hold:
    step: str
    reserved: Decimal
    settled: Decimal | None = None

    @property
    def is_open(self) -> bool:
        return self.settled is None


class CostLedger:
    """Budget ledger for one workflow; see the module docstring for the rules."""

    def __init__(self, workflow_id: str, workflow_cap_usd: object) -> None:
        if not isinstance(workflow_id, str) or not workflow_id.strip():
            raise LedgerError(f"workflow_id must be a non-empty string, got {workflow_id!r}")
        self._workflow_id = workflow_id.strip()
        self._cap = _non_negative(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, _Hold] = {}
        self._log: list[AuditEntry] = []

    @property
    def workflow_id(self) -> str:
        return self._workflow_id

    def _reserved_total(self) -> Decimal:
        return sum((h.reserved for h in self._holds.values() if h.is_open), _ZERO)

    def _settled_total(self) -> Decimal:
        return sum((h.settled for h in self._holds.values() if not h.is_open), _ZERO)

    def _record(self, action: str, step: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step, amount))

    def reserve(self, step: str, amount: object) -> Decimal:
        """Hold ``amount`` for ``step`` and return the held amount.

        Raises :class:`DuplicateReservationError` if the step already has a
        hold, and :class:`BudgetExceededError` if the hold would push
        reserved plus settled money past the cap.  A refused reservation
        leaves the ledger unchanged.
        """
        name = _step_name(step)
        if name in self._holds:
            raise DuplicateReservationError(f"step {name!r} already has a reservation")
        hold_amount = _non_negative(amount, "amount")
        committed = self._reserved_total() + self._settled_total()
        available = self._cap - committed
        if hold_amount > available:
            raise BudgetExceededError(
                f"reserving {hold_amount} for {name!r} exceeds available {available}"
            )
        self._holds[name] = _Hold(name, hold_amount)
        self._record("reserve", name, hold_amount)
        return hold_amount

    def settle(self, step: str, actual: object) -> Decimal:
        """Charge ``actual`` against the hold for ``step``; return the released remainder.

        Raises :class:`UnreservedStepError` for a step that was never reserved,
        :class:`InvalidTransitionError` for a step that already settled, and
        :class:`BudgetExceededError` when ``actual`` exceeds the hold.  The
        remainder ``reserved - actual`` is released and logged as ``release``
        when it is positive.
        """
        name = _step_name(step)
        hold = self._holds.get(name)
        if hold is None:
            raise UnreservedStepError(f"step {name!r} has no reservation to settle")
        if not hold.is_open:
            raise InvalidTransitionError(f"step {name!r} has already settled")
        charge = _non_negative(actual, "actual")
        if charge > hold.reserved:
            raise BudgetExceededError(
                f"actual {charge} for {name!r} exceeds its reservation {hold.reserved}"
            )
        released = hold.reserved - charge
        hold.settled = charge
        self._record("settle", name, charge)
        if released > 0:
            self._record("release", name, released)
        return released

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances; identical state gives identical snapshots."""
        reserved = self._reserved_total()
        settled = self._settled_total()
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=reserved,
            settled_usd=settled,
            available_usd=self._cap - reserved - settled,
        )

    def released_total(self) -> Decimal:
        """Return the sum of all remainders released by settlements."""
        return sum(
            (h.reserved - h.settled for h in self._holds.values() if not h.is_open),
            _ZERO,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all audit entries in the order they happened."""
        return tuple(self._log)
