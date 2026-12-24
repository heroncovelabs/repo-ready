"""Exact-Decimal cost ledger for multi-step workflows.

A step moves through ``reserve`` -> ``settle`` or ``reserve`` -> ``release``.
The invariant ``settled + reserved <= cap`` holds after every operation, and a
refused operation changes neither balances nor the audit log.

Amounts are ``Decimal``, ``int`` or numeric ``str`` values; ``float`` is
refused. Charges and holds are rounded to whole cents with ``ROUND_HALF_UP``.
The cap is rounded down, so rounding never raises the budget.

Stdlib only. No I/O, clock or randomness: equal operation sequences produce
equal snapshots and audit logs.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation, localcontext

CENT = Decimal("0.01")
MAX_AMOUNT_USD = Decimal("1000000000000000")

# Private context so a caller's precision or traps cannot alter ledger results.
_CONTEXT = Context(prec=50, traps=[InvalidOperation])
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for every refused ledger operation."""


class InvalidAmountError(LedgerError):
    """An amount is not an exact, finite, non-negative, in-range value."""


class OverBudgetError(LedgerError):
    """An operation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """A step operation is not allowed in the step's current state."""


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return JSON-safe two-decimal strings in a fixed key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One accepted operation and the balances immediately after it.

    ``amount`` is the hold placed (``reserve``), the actual charge
    (``settle``) or zero (``release``). ``released`` is the unused part of the
    hold returned by this operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


@dataclass(frozen=True)
class StepRecord:
    """A step's state: ``reserved``, ``settled`` or ``released``."""

    step_id: str
    state: str
    hold: Decimal
    charged: Decimal = _ZERO
    released: Decimal = _ZERO


@dataclass(frozen=True)
class Reconciliation:
    """Result of replaying the audit log against the ledger's step records.

    ``balanced`` means the replay matches the live balances. ``complete``
    means that, in addition, no hold is still open.
    """

    balanced: bool
    complete: bool
    open_steps: tuple[str, ...]
    steps: tuple[StepRecord, ...]
    balance: BalanceSnapshot


def _money(value: object, rounding: str = ROUND_HALF_UP) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(f"amount must be Decimal, int or str, not {type(value).__name__}")
    try:
        with localcontext(_CONTEXT):
            amount = Decimal(value)
            if not amount.is_finite():
                raise InvalidAmountError("amount must be finite")
            if amount < 0:
                raise InvalidAmountError("amount must not be negative")
            if amount > MAX_AMOUNT_USD:
                raise InvalidAmountError("amount is too large")
            # copy_abs turns a negative zero into plain zero.
            return amount.copy_abs().quantize(CENT, rounding=rounding)
    except InvalidOperation:
        raise InvalidAmountError("amount is not a valid decimal number") from None


class WorkflowCostLedger:
    """Track holds and charges for one workflow against ``workflow_cap_usd``."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _money(workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._steps: dict[str, StepRecord] = {}
        self._log: list[AuditEntry] = []

    def snapshot(self) -> BalanceSnapshot:
        with localcontext(_CONTEXT):
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, self._released, available)

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold for a step. A step id can be reserved only once."""
        if not isinstance(step_id, str) or not step_id.strip():
            raise InvalidTransitionError("step_id must be a non-empty string")
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} was already reserved")
        hold = _money(amount_usd)
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(f"reserving {hold} for step {step_id!r} exceeds available {available}")
        with localcontext(_CONTEXT):
            self._reserved += hold
        self._steps[step_id] = StepRecord(step_id, "reserved", hold)
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge a held step's actual cost and release any unused remainder.

        A charge above the hold is accepted only if the excess fits in the
        available balance; otherwise the hold stays open.
        """
        step = self._open_step(step_id)
        actual = _money(actual_usd)
        available = self.snapshot().available
        with localcontext(_CONTEXT):
            if actual - step.hold > available:
                raise OverBudgetError(
                    f"settling {actual} for step {step_id!r} exceeds hold {step.hold} "
                    f"plus available {available}"
                )
            released = max(step.hold - actual, _ZERO)
        return self._close(step, "settle", "settled", actual, released)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel an open hold without charging anything."""
        step = self._open_step(step_id)
        return self._close(step, "release", "released", _ZERO, step.hold)

    def reconcile(self) -> Reconciliation:
        """Replay the audit log and compare it with balances and step records."""
        holds: dict[str, Decimal] = {}
        settled = released = _ZERO
        with localcontext(_CONTEXT):
            for entry in self._log:
                if entry.action == "reserve":
                    holds[entry.step_id] = entry.amount
                else:
                    holds.pop(entry.step_id)
                    settled += entry.amount
                    released += entry.released
            reserved = sum(holds.values(), _ZERO)
            steps = tuple(self._steps[key] for key in sorted(self._steps))
            balance = self.snapshot()
            open_steps = tuple(s.step_id for s in steps if s.state == "reserved")
            balanced = (
                (reserved, settled, released) == (balance.reserved, balance.settled, balance.released)
                and reserved == sum((s.hold for s in steps if s.state == "reserved"), _ZERO)
                and settled == sum((s.charged for s in steps), _ZERO)
                and released == sum((s.released for s in steps), _ZERO)
                and reserved + settled <= self._cap
            )
        return Reconciliation(balanced, balanced and not open_steps, open_steps, steps, balance)

    def _open_step(self, step_id: str) -> StepRecord:
        step = self._steps.get(step_id) if isinstance(step_id, str) else None
        if step is None:
            raise InvalidTransitionError(f"step {step_id!r} has no reservation")
        if step.state != "reserved":
            raise InvalidTransitionError(f"step {step_id!r} is already {step.state}")
        return step

    def _close(
        self, step: StepRecord, action: str, state: str, charged: Decimal, released: Decimal
    ) -> AuditEntry:
        with localcontext(_CONTEXT):
            self._reserved -= step.hold
            self._settled += charged
            self._released += released
        self._steps[step.step_id] = StepRecord(step.step_id, state, step.hold, charged, released)
        return self._record(action, step.step_id, charged, released)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(len(self._log) + 1, action, step_id, amount, released, self.snapshot())
        self._log.append(entry)
        return entry
