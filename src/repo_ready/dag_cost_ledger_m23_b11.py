"""Exact-Decimal cost ledger for multi-step workflows.

Each step follows one lifecycle::

    (unknown) --reserve--> reserved --settle--> settled
                                    --release-> released

``reserve`` holds money against the workflow cap, ``settle`` converts the hold
into an actual charge and returns any unused remainder to the available
balance, and ``release`` cancels a hold without charging.  A step id can be
reserved only once, even after it has been settled or released.

``settled + reserved`` never exceeds ``workflow_cap_usd``.  A settlement above
the step's hold (an overrun) is accepted only when the excess fits in the
available balance.  Refused operations raise and leave the ledger and its audit
log unchanged.

Amounts accept ``Decimal``, ``int`` or numeric ``str`` values; floats are
rejected.  Negative values are rejected before rounding, and every accepted
amount is rounded half-up to cents before it is checked or recorded.  Audit
entries are ordered by a sequence number and carry no timestamps.  Only the
Python standard library is used.  The ledger is not thread-safe.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import ROUND_HALF_UP, Context, Decimal, InvalidOperation, localcontext

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "Reconciliation",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
_MAX_AMOUNT = Decimal("1E+18")
# A private context keeps results exact whatever the caller's context is.
_CONTEXT = Context(prec=50, rounding=ROUND_HALF_UP)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that allows the operation."""


def _to_cents(name: str, value: object) -> Decimal:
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
        # Adding zero turns "-0.00" into "0.00".
        return number.quantize(_CENTS) + _ZERO


def _as_dict(record: object) -> dict:
    result = {}
    for item in fields(record):
        value = getattr(record, item.name)
        result[item.name] = str(value) if isinstance(value, Decimal) else value
    return result


@dataclass(frozen=True)
class BalanceSnapshot:
    """Workflow balances; ``available == cap - reserved - settled``."""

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
    """One successful transition and the balances that resulted from it.

    ``amount`` is the hold for ``reserve``, the actual charge for ``settle``
    and the cancelled hold for ``release``.  ``released`` is the money returned
    by this transition and ``overrun`` the charge in excess of the hold.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    overrun: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        result = _as_dict(self)
        result["balance"] = self.balance.to_dict()
        return result


@dataclass(frozen=True)
class Reconciliation:
    """Totals rebuilt from the audit log and checked against the balances.

    ``balanced`` is true when
    ``total_held + total_overrun == settled + released + reserved``, the
    rebuilt settled, released and open-hold totals match the ledger, and the
    cap is respected.
    """

    balance: BalanceSnapshot
    total_held: Decimal
    total_overrun: Decimal
    open_steps: tuple[str, ...]
    balanced: bool

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        result = _as_dict(self)
        result["balance"] = self.balance.to_dict()
        result["open_steps"] = list(self.open_steps)
        return result


class WorkflowCostLedger:
    """Track holds and charges for the steps of one capped workflow."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._steps: dict[str, str] = {}
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful transitions, oldest first."""
        return tuple(self._log)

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

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Hold ``amount_usd`` for a new step."""
        self._check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise InvalidTransitionError(
                f"step {step_id!r} is already {self._steps[step_id]}; cannot reserve again"
            )
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"cannot reserve {amount} for step {step_id!r}: only {available} available"
            )
        self._holds[step_id] = amount
        self._steps[step_id] = "reserved"
        return self._record("reserve", step_id, amount, _ZERO, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge the actual cost of a reserved step and release the remainder."""
        self._check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        hold = self._open_hold(step_id, "settle")
        with localcontext(_CONTEXT):
            released = max(hold - actual, _ZERO)
            overrun = max(actual - hold, _ZERO)
            available = self.snapshot().available
            if overrun > available:
                raise OverBudgetError(
                    f"cannot settle {actual} for step {step_id!r}: overrun {overrun} "
                    f"exceeds {available} available"
                )
            self._settled += actual
            self._released += released
        del self._holds[step_id]
        self._steps[step_id] = "settled"
        return self._record("settle", step_id, actual, released, overrun)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the hold of a reserved step without charging it."""
        self._check_step_id(step_id)
        hold = self._open_hold(step_id, "release")
        with localcontext(_CONTEXT):
            self._released += hold
        del self._holds[step_id]
        self._steps[step_id] = "released"
        return self._record("release", step_id, hold, hold, _ZERO)

    def reconcile(self) -> Reconciliation:
        """Rebuild totals from the audit log and compare them with the balances."""
        balance = self.snapshot()
        with localcontext(_CONTEXT):
            holds: dict[str, Decimal] = {}
            total_held = total_overrun = settled = released = _ZERO
            for entry in self._log:
                if entry.action == "reserve":
                    holds[entry.step_id] = entry.amount
                    total_held += entry.amount
                    continue
                del holds[entry.step_id]
                released += entry.released
                total_overrun += entry.overrun
                if entry.action == "settle":
                    settled += entry.amount
            reserved = sum(holds.values(), _ZERO)
            balanced = (
                holds == self._holds
                and settled == balance.settled
                and released == balance.released
                and total_held + total_overrun == settled + released + reserved
                and balance.available >= 0
            )
        return Reconciliation(
            balance=balance,
            total_held=total_held,
            total_overrun=total_overrun,
            open_steps=tuple(sorted(holds)),
            balanced=balanced,
        )

    @staticmethod
    def _check_step_id(step_id: object) -> None:
        if not isinstance(step_id, str):
            raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
        if not step_id.strip():
            raise ValueError("step_id must not be blank")

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        if step_id not in self._holds:
            state = self._steps.get(step_id, "not reserved")
            raise InvalidTransitionError(f"cannot {action} step {step_id!r}: it is {state}")
        return self._holds[step_id]

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal, overrun: Decimal
    ) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            overrun=overrun,
            balance=self.snapshot(),
        )
        self._log.append(entry)
        return entry
