"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`CostLedger` holds a workflow budget cap (``workflow_cap_usd``).
Each step first takes a reservation hold with :meth:`CostLedger.reserve`;
when the step finishes, :meth:`CostLedger.settle` records the actual charge
and releases the unused remainder of the hold back to the available budget
(a partial refund).

Rules:

- All money is :class:`~decimal.Decimal`, quantized to whole cents with
  ``ROUND_HALF_UP``.  Floats are rejected because they are not exact.
- Amounts must be finite and non-negative; a cap must be too.
- ``reserved + settled`` may never exceed the cap, so a reservation that
  would over-commit the workflow is refused and nothing changes.
- A step can be reserved once.  Only a reserved (unsettled) step can be
  settled, and its actual charge may not exceed its hold.
- Only successful operations are written to the audit log, which is ordered
  by a 1-based sequence number.

Balance snapshots report ``cap``, ``reserved`` (open holds), ``settled``
(actual charges) and ``available`` (``cap - reserved - settled``).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "CostLedger",
    "DuplicateReservationError",
    "InvalidAmountError",
    "LedgerError",
    "SettlementResult",
    "UnreservedStepError",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class InvalidAmountError(LedgerError):
    """An amount, cap or step identifier is malformed, negative or not finite."""


class BudgetExceededError(LedgerError):
    """An operation would take the workflow past its cap or a hold."""


class DuplicateReservationError(LedgerError):
    """A step already holds or has settled a reservation."""


class UnreservedStepError(LedgerError):
    """A settlement names a step that has no open reservation."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position at one moment; every field is a cents-quantized Decimal."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition.

    ``action`` is ``"open"``, ``"reserve"`` or ``"settle"``.  ``amount_usd`` is
    the cap for ``open``, the hold for ``reserve`` and the actual charge for
    ``settle``.  ``available_after`` is the available budget after the entry.
    """

    sequence: int
    action: str
    step_id: str | None
    amount_usd: Decimal
    available_after: Decimal


@dataclass(frozen=True)
class SettlementResult:
    """Outcome of settling one step."""

    step_id: str
    reserved_usd: Decimal
    charged_usd: Decimal
    released_usd: Decimal


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded to whole cents.

    Accepts ``int``, ``str`` (decimal notation) and ``Decimal``.  Raises
    :class:`InvalidAmountError` for floats, booleans, other types, unparsable
    or non-finite values, negative values and values too large to represent.
    """
    if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
        raise InvalidAmountError(f"{field} must be a Decimal, int or str, got {value!r}")
    try:
        number = Decimal(value.strip()) if isinstance(value, str) else Decimal(value)
    except (InvalidOperation, ValueError):
        raise InvalidAmountError(f"{field} is not a decimal number: {value!r}") from None
    if not number.is_finite():
        raise InvalidAmountError(f"{field} must be finite, got {value!r}")
    if number < 0:
        raise InvalidAmountError(f"{field} must not be negative, got {value!r}")
    try:
        return number.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise InvalidAmountError(f"{field} is too large: {value!r}") from None


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidAmountError(f"step_id must be a non-empty string, got {value!r}")
    return value.strip()


class CostLedger:
    """Budget ledger with per-step reservation holds and settlement."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._released = ZERO
        self._log: list[AuditEntry] = []
        self._record("open", None, self._cap)

    def _reserved_total(self) -> Decimal:
        return sum(self._holds.values(), ZERO)

    def _settled_total(self) -> Decimal:
        return sum(self._settled.values(), ZERO)

    def _available(self) -> Decimal:
        return self._cap - self._reserved_total() - self._settled_total()

    def _record(self, action: str, step_id: str | None, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount_usd=amount,
                available_after=self._available(),
            )
        )

    def reserve(self, step_id: str, amount_usd: object) -> Decimal:
        """Place a hold of ``amount_usd`` for ``step_id`` and return the hold.

        Raises :class:`DuplicateReservationError` if the step already holds or
        has settled a reservation, and :class:`BudgetExceededError` if the hold
        is larger than the available budget.
        """
        step = _step_id(step_id)
        amount = to_cents(amount_usd, "amount_usd")
        if step in self._holds or step in self._settled:
            raise DuplicateReservationError(f"step {step!r} already has a reservation")
        if amount > self._available():
            raise BudgetExceededError(
                f"reserving {amount} for {step!r} exceeds available "
                f"{self._available()}"
            )
        self._holds[step] = amount
        self._record("reserve", step, amount)
        return amount

    def settle(self, step_id: str, actual_usd: object) -> SettlementResult:
        """Settle a reserved step with its actual charge.

        The unused part of the hold is released back to the available budget.
        Raises :class:`UnreservedStepError` if the step has no open reservation
        (never reserved, or already settled) and :class:`BudgetExceededError`
        if the actual charge is larger than the hold.
        """
        step = _step_id(step_id)
        actual = to_cents(actual_usd, "actual_usd")
        if step not in self._holds:
            raise UnreservedStepError(f"step {step!r} has no open reservation")
        held = self._holds[step]
        if actual > held:
            raise BudgetExceededError(
                f"actual {actual} for {step!r} exceeds its reservation {held}"
            )
        remainder = held - actual
        del self._holds[step]
        self._settled[step] = actual
        self._released += remainder
        self._record("settle", step, actual)
        return SettlementResult(
            step_id=step, reserved_usd=held, charged_usd=actual, released_usd=remainder
        )

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available amounts."""
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=self._reserved_total(),
            settled_usd=self._settled_total(),
            available_usd=self._available(),
        )

    @property
    def released_usd(self) -> Decimal:
        """Total remainder returned to the budget by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful transitions in the order they happened."""
        return tuple(self._log)
