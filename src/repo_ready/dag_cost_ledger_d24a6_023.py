"""Exact-Decimal cost ledger for a multi-step workflow.

A :class:`WorkflowCostLedger` has a fixed budget cap.  Each step moves through::

    (none) --reserve--> reserved --settle--> settled
                        reserved --release--> released

``reserve`` places a hold against the cap.  ``settle`` records the actual
charge and releases the unused remainder of the hold.  ``release`` cancels the
hold without a charge.  A step id can be reserved only once.

Balances
--------
::

    reserved  = sum of outstanding holds
    settled   = sum of actual charges
    released  = sum of hold amounts returned without being charged
    available = cap - reserved - settled

Amounts are ``Decimal``, ``int`` or numeric ``str`` values; floats are rejected.
Negative, non-finite and implausibly large amounts are rejected.  Holds and
charges are rounded half-up to cents.  The cap is rounded down to cents, so
rounding never raises the budget.  A charge may not exceed its step's hold.

A refused operation raises and leaves both balances and audit log unchanged.
Output contains no timestamps or random ids, so it is deterministic.  A ledger
is not thread-safe.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import (
    ROUND_DOWN,
    ROUND_HALF_UP,
    Context,
    Decimal,
    InvalidOperation,
    localcontext,
)

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateReservationError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
_MAX_AMOUNT = Decimal("1000000000000000")
# Private context so a caller's decimal settings cannot make sums inexact.
_CONTEXT = Context(prec=50)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class OverBudgetError(LedgerError):
    """A hold exceeds the available budget, or a charge exceeds its hold."""


class DuplicateReservationError(LedgerError):
    """The step id has already been reserved."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that allows the operation."""


class ReconciliationError(LedgerError):
    """The audit log does not agree with the ledger balances."""


def _to_cents(name: str, value: object, rounding: str = ROUND_HALF_UP) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    with localcontext(_CONTEXT):
        try:
            number = Decimal(value)
        except InvalidOperation:
            raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
        if not number.is_finite():
            raise ValueError(f"{name} must be finite")
        if number < 0:
            raise ValueError(f"{name} must not be negative")
        if number > _MAX_AMOUNT:
            raise ValueError(f"{name} must not exceed {_MAX_AMOUNT}")
        # copy_abs turns "-0" into "0".
        return number.copy_abs().quantize(_CENTS, rounding=rounding)


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id.strip():
        raise ValueError("step_id must not be blank")


def _as_dict(record: object) -> dict:
    result = {}
    for item in fields(record):
        value = getattr(record, item.name)
        if isinstance(value, BalanceSnapshot):
            value = value.to_dict()
        elif isinstance(value, Decimal):
            value = str(value)
        result[item.name] = value
    return result


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances at one point in time, each in whole cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _as_dict(self)


@dataclass(frozen=True)
class AuditEntry:
    """One successful transition.

    ``amount`` is the hold placed (``reserve``), the actual charge (``settle``)
    or zero (``release``).  ``released`` is the part of the hold returned to the
    budget.  ``balance`` is the snapshot after the transition.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _as_dict(self)


class WorkflowCostLedger:
    """Track holds and charges of workflow steps against one budget cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._holds: dict[str, Decimal] = {}
        self._seen: set[str] = set()
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: Decimal | int | str) -> AuditEntry:
        """Hold ``amount`` for a new step."""
        _check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._seen:
            raise DuplicateReservationError(f"step {step_id!r} was already reserved")
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(
                f"cannot reserve {hold} for step {step_id!r}: only {available} available"
            )
        self._seen.add(step_id)
        self._holds[step_id] = hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: Decimal | int | str) -> AuditEntry:
        """Charge ``actual`` to a reserved step and release the remainder."""
        _check_step_id(step_id)
        charge = _to_cents("actual", actual)
        hold = self._outstanding(step_id, "settle")
        if charge > hold:
            raise OverBudgetError(
                f"cannot settle {charge} for step {step_id!r}: only {hold} reserved"
            )
        with localcontext(_CONTEXT):
            remainder = hold - charge
            self._settled += charge
            self._released += remainder
        del self._holds[step_id]
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel a reserved step's hold without charging it."""
        _check_step_id(step_id)
        hold = self._outstanding(step_id, "release")
        with localcontext(_CONTEXT):
            self._released += hold
        del self._holds[step_id]
        return self._record("release", step_id, _ZERO, hold)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(_CONTEXT):
            reserved = sum(self._holds.values(), _ZERO)
            return BalanceSnapshot(
                cap=self._cap,
                reserved=reserved,
                settled=self._settled,
                released=self._released,
                available=self._cap - reserved - self._settled,
            )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all entries in the order they happened."""
        return tuple(self._log)

    def open_holds(self) -> dict[str, Decimal]:
        """Return outstanding holds keyed by step id, sorted by step id."""
        return dict(sorted(self._holds.items()))

    def reconcile(self) -> BalanceSnapshot:
        """Replay the audit log and check it against the current balances.

        Returns the current snapshot.  Raises :class:`ReconciliationError` if
        the replayed holds, charges or releases disagree with the ledger.
        Steps still holding a reservation are allowed; see :meth:`open_holds`.
        """
        holds: dict[str, Decimal] = {}
        settled = released = _ZERO
        with localcontext(_CONTEXT):
            for entry in self._log:
                if entry.action == "reserve":
                    holds[entry.step_id] = entry.amount
                    continue
                hold = holds.pop(entry.step_id, None)
                if hold is None or hold != entry.amount + entry.released:
                    raise ReconciliationError(
                        f"entry {entry.sequence} does not match a hold"
                    )
                settled += entry.amount
                released += entry.released
        current = self.snapshot()
        if (holds != self._holds or settled != current.settled
                or released != current.released or current.available < 0):
            raise ReconciliationError("audit log does not match ledger balances")
        return current

    def _outstanding(self, step_id: str, action: str) -> Decimal:
        if step_id in self._holds:
            return self._holds[step_id]
        reason = "is already closed" if step_id in self._seen else "was never reserved"
        raise InvalidTransitionError(f"cannot {action} step {step_id!r}: it {reason}")

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._log.append(entry)
        return entry
