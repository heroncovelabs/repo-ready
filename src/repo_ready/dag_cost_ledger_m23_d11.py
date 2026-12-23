"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` holds money for each workflow step before it runs
(``reserve``) and reconciles the hold with the real charge afterwards
(``settle``).  Committed money, meaning open holds plus settled charges, never
exceeds the workflow cap.

Amounts must be finite, non-negative :class:`~decimal.Decimal` values and are
stored in whole cents.  Holds and charges round half up; the cap rounds down so
that rounding never raises it.  All arithmetic runs in a private decimal
context, so the caller's context has no effect.

A step may be reserved once and settled once.  A charge below its hold releases
the remainder.  A charge above its hold is accepted only if the available
balance covers the excess.  A refused operation leaves the ledger and its audit
log unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation, localcontext

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")
_CONTEXT = Context(prec=100, rounding=ROUND_HALF_UP)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class InvalidAmountError(LedgerError):
    """An amount is negative, non-finite or too large to hold in cents."""


class OverBudgetError(LedgerError):
    """An operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """A step was reserved more than once."""


class InvalidSettlementError(LedgerError):
    """A step was settled without an open reservation."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Workflow balances in USD; ``available == cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as two-place strings in a fixed key order."""
        return {
            "cap": f"{self.cap:f}",
            "reserved": f"{self.reserved:f}",
            "settled": f"{self.settled:f}",
            "available": f"{self.available:f}",
        }


@dataclass(frozen=True)
class StepRecord:
    """State of one step.

    ``actual`` is ``None`` while the hold is open.  ``released`` is the unused
    part of the hold returned to the workflow at settlement.
    """

    step_id: str
    held: Decimal
    actual: Decimal | None
    released: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful operation.

    ``sequence`` starts at 1.  ``action`` is ``"reserve"`` or ``"settle"``, and
    ``amount`` is the hold or the actual charge respectively.  ``balance`` is
    the snapshot taken immediately after the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


class WorkflowCostLedger:
    """Track holds, charges and released remainders against one workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal) -> None:
        """Open a ledger with ``workflow_cap_usd`` available.

        Raises ``TypeError`` if the cap is not a ``Decimal`` and
        :class:`InvalidAmountError` if it is not a usable amount.
        """
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._steps: dict[str, StepRecord] = {}
        self._log: list[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Total of all hold remainders released by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful operations in the order they happened."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(_CONTEXT):
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def step(self, step_id: str) -> StepRecord:
        """Return the record for ``step_id``; raise ``KeyError`` if never reserved."""
        return self._steps[step_id]

    def reserve(self, step_id: str, amount_usd: Decimal) -> AuditEntry:
        """Hold ``amount_usd`` for ``step_id``.

        Raises ``TypeError`` for a wrongly typed argument,
        :class:`InvalidAmountError` for an unusable amount,
        :class:`DuplicateReservationError` if the step was ever reserved and
        :class:`OverBudgetError` if the hold exceeds the available balance.
        """
        _require_str(step_id)
        amount = _to_cents("amount_usd", amount_usd, ROUND_HALF_UP)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"cannot reserve {amount:f} for step {step_id!r}: only {available:f} available"
            )
        with localcontext(_CONTEXT):
            self._reserved += amount
        self._steps[step_id] = StepRecord(step_id, amount, None, _ZERO)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal) -> AuditEntry:
        """Replace the hold on ``step_id`` with the charge ``actual_usd``.

        Raises ``TypeError`` for a wrongly typed argument,
        :class:`InvalidAmountError` for an unusable amount,
        :class:`InvalidSettlementError` if the step has no open reservation and
        :class:`OverBudgetError` if the charge exceeds the hold by more than the
        available balance, in which case the hold stays open.
        """
        _require_str(step_id)
        actual = _to_cents("actual_usd", actual_usd, ROUND_HALF_UP)
        record = self._steps.get(step_id)
        if record is None:
            raise InvalidSettlementError(f"step {step_id!r} was never reserved")
        if record.actual is not None:
            raise InvalidSettlementError(f"step {step_id!r} is already settled")
        available = self.snapshot().available
        with localcontext(_CONTEXT):
            if actual - record.held > available:
                raise OverBudgetError(
                    f"cannot settle {actual:f} for step {step_id!r}: "
                    f"hold {record.held:f} plus {available:f} available is not enough"
                )
            released = max(record.held - actual, _ZERO)
            self._reserved -= record.held
            self._settled += actual
            self._released += released
        self._steps[step_id] = StepRecord(step_id, record.held, actual, released)
        return self._record("settle", step_id, actual, released)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            len(self._log) + 1, action, step_id, amount, released, self.snapshot()
        )
        self._log.append(entry)
        return entry


def _require_str(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError("step_id must be a str")


def _to_cents(name: str, value: object, rounding: str) -> Decimal:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal")
    if not value.is_finite():
        raise InvalidAmountError(f"{name} must be finite")
    if value < 0:
        raise InvalidAmountError(f"{name} must be non-negative")
    with localcontext(_CONTEXT):
        try:
            # Adding zero turns a negative zero into a positive one.
            return value.quantize(CENT, rounding=rounding) + _ZERO
        except InvalidOperation as exc:
            raise InvalidAmountError(f"{name} is too large") from exc
