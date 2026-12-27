"""Exact-Decimal cost ledger for multi-step workflows.

Pure standard library.  :class:`WorkflowCostLedger` tracks the spend of one
workflow against a fixed budget cap:

- :meth:`~WorkflowCostLedger.reserve` places a hold for a step before it
  runs.  The hold counts against the cap straight away, so the sum of open
  holds and settled charges can never exceed ``workflow_cap_usd``;
- :meth:`~WorkflowCostLedger.settle` records the actual charge of a reserved
  step.  The charge may not exceed the hold; any remainder of the hold is
  released back to the available balance (a partial refund);
- :meth:`~WorkflowCostLedger.release` cancels a reservation that will not be
  charged and releases the whole hold.

Every amount is a :class:`~decimal.Decimal`, an ``int`` or a decimal string.
Floats are refused because they cannot represent cents exactly.  Amounts are
rounded to whole cents with ``ROUND_HALF_UP`` before use, and negative
amounts, duplicate step reservations and transitions from the wrong state
raise :class:`CostLedgerError`.

:meth:`~WorkflowCostLedger.snapshot` returns a :class:`BalanceSnapshot` and
:attr:`~WorkflowCostLedger.audit_log` the ordered :class:`AuditEntry`
records, one per accepted operation.  Refused operations leave the ledger
and its audit log unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Tuple, Union

CENT = Decimal("0.01")

STATE_RESERVED = "reserved"
STATE_SETTLED = "settled"
STATE_RELEASED = "released"

ACTION_RESERVE = "reserve"
ACTION_SETTLE = "settle"
ACTION_RELEASE = "release"

Amount = Union[Decimal, int, str]


class CostLedgerError(ValueError):
    """Raised when a ledger operation is invalid or would exceed the cap."""


def to_cents(value: Amount) -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded to whole cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise CostLedgerError(
            f"amount must be a Decimal, int or decimal string, not {type(value).__name__}"
        )
    try:
        amount = Decimal(value.strip() if isinstance(value, str) else value)
    except InvalidOperation:
        raise CostLedgerError(f"amount is not a decimal number: {value!r}") from None
    if not amount.is_finite():
        raise CostLedgerError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise CostLedgerError(f"amount must not be negative: {value!r}")
    # abs() turns a signed zero such as Decimal("-0") into plain 0.00.
    return abs(amount.quantize(CENT, rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances at one point in time."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> Dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger operation and the balances right after it."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> Dict[str, object]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


@dataclass
class _Step:
    hold: Decimal
    state: str = STATE_RESERVED
    charged: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds and settlement."""

    def __init__(self, workflow_cap_usd: Amount) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: Dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._log: List[AuditEntry] = []

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> str:
        return self._step(step_id).state

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: Amount) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        _check_step_id(step_id)
        hold = to_cents(amount)
        if step_id in self._steps:
            raise CostLedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise CostLedgerError(
                f"reserving {hold} for step {step_id!r} exceeds the available {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        return self._record(ACTION_RESERVE, step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual: Amount) -> BalanceSnapshot:
        """Charge ``actual`` to a reserved step and release the rest of its hold."""
        step = self._open_step(step_id, ACTION_SETTLE)
        charge = to_cents(actual)
        if charge > step.hold:
            raise CostLedgerError(
                f"charge {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        refund = step.hold - charge
        step.state = STATE_SETTLED
        step.charged = charge
        self._reserved -= step.hold
        self._settled += charge
        self._released += refund
        return self._record(ACTION_SETTLE, step_id, charge, refund)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the reservation of ``step_id`` and release its whole hold."""
        step = self._open_step(step_id, ACTION_RELEASE)
        step.state = STATE_RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record(ACTION_RELEASE, step_id, Decimal("0.00"), step.hold)

    def _step(self, step_id: str) -> _Step:
        _check_step_id(step_id)
        try:
            return self._steps[step_id]
        except KeyError:
            raise CostLedgerError(f"step {step_id!r} has no reservation") from None

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._step(step_id)
        if step.state != STATE_RESERVED:
            raise CostLedgerError(
                f"cannot {action} step {step_id!r}: it is already {step.state}"
            )
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance


def _check_step_id(step_id: str) -> None:
    if not isinstance(step_id, str) or not step_id.strip():
        raise CostLedgerError(f"step_id must be a non-empty string: {step_id!r}")
