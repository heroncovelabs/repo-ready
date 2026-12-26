"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget capped at
``workflow_cap_usd``.  Each step first reserves a hold, then is settled with
its actual charge (any unused part of the hold is released back to the
budget) or released entirely without charge.

Model
-----
::

    reserved  = sum of holds in state "reserved"
    settled   = sum of actual charges of settled steps
    available = cap - reserved - settled

Rules
-----
* Amounts are ``Decimal``, ``int`` or numeric ``str``; floats and bools are
  rejected.  Amounts are rounded half-up to whole cents on entry.
* Negative amounts are rejected.
* A reservation may not push ``reserved + settled`` past the cap.
* A step can be reserved only once.  Only a reserved step can be settled or
  released; a settlement may not exceed the step's hold.
* Every accepted operation appends one :class:`AuditEntry`.  Sequence numbers
  are contiguous, so the log is deterministic and replayable.
* :meth:`WorkflowCostLedger.reconcile` cross-checks the audit log against the
  current balances.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateStepError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationReport",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for ledger rule violations."""


class OverBudgetError(LedgerError):
    """Raised when an operation would exceed the cap or a step's hold."""


class DuplicateStepError(LedgerError):
    """Raised when a step is reserved more than once."""


class InvalidTransitionError(LedgerError):
    """Raised when a step is settled or released from an invalid state."""


def _money(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


def _step_id(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"step_id must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("step_id must not be empty")
    return value


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all quantized to cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger operation.

    ``hold`` is the reservation amount involved, ``settled`` the actual charge
    and ``released`` the amount returned to the budget.
    """

    sequence: int
    action: str
    step_id: str
    hold: Decimal
    settled: Decimal
    released: Decimal

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "hold": str(self.hold),
            "settled": str(self.settled),
            "released": str(self.released),
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Result of :meth:`WorkflowCostLedger.reconcile`."""

    ok: bool
    problems: tuple[str, ...] = field(default=())


@dataclass
class _Step:
    hold: Decimal
    status: str
    settled: Decimal = _ZERO
    released: Decimal = _ZERO


class WorkflowCostLedger:
    """Budget ledger for one workflow with per-step reservation holds."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _money("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def _reserved(self) -> Decimal:
        return sum(
            (s.hold for s in self._steps.values() if s.status == _RESERVED),
            _ZERO,
        )

    def _settled(self) -> Decimal:
        return sum((s.settled for s in self._steps.values()), _ZERO)

    def snapshot(self) -> BalanceSnapshot:
        reserved = self._reserved()
        settled = self._settled()
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def _record(self, action: str, step_id: str, hold: Decimal,
                settled: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            hold=hold,
            settled=settled,
            released=released,
        )
        self._log.append(entry)
        return entry

    def reserve(self, step_id: object, amount: object) -> AuditEntry:
        """Place a hold of ``amount`` for ``step_id``.

        Raises :class:`DuplicateStepError` if the step already has a hold and
        :class:`OverBudgetError` if the hold would exceed the available budget.
        """
        step = _step_id(step_id)
        hold = _money("amount", amount)
        if step in self._steps:
            raise DuplicateStepError(f"step {step!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(
                f"reserving {hold} for {step!r} exceeds available {available}"
            )
        self._steps[step] = _Step(hold=hold, status=_RESERVED)
        return self._record("reserve", step, hold, _ZERO, _ZERO)

    def settle(self, step_id: object, actual: object) -> AuditEntry:
        """Charge ``actual`` against the hold of ``step_id``.

        The unused part of the hold is released back to the budget.  Raises
        :class:`InvalidTransitionError` if the step is not reserved and
        :class:`OverBudgetError` if ``actual`` exceeds the hold.
        """
        step = _step_id(step_id)
        charge = _money("actual", actual)
        state = self._reserved_step(step, "settle")
        if charge > state.hold:
            raise OverBudgetError(
                f"settling {charge} for {step!r} exceeds its hold {state.hold}"
            )
        refund = state.hold - charge
        state.status = _SETTLED
        state.settled = charge
        state.released = refund
        return self._record("settle", step, state.hold, charge, refund)

    def release(self, step_id: object) -> AuditEntry:
        """Release the whole hold of ``step_id`` without any charge."""
        step = _step_id(step_id)
        state = self._reserved_step(step, "release")
        state.status = _RELEASED
        state.released = state.hold
        return self._record("release", step, state.hold, _ZERO, state.hold)

    def _reserved_step(self, step: str, action: str) -> _Step:
        state = self._steps.get(step)
        if state is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step!r}")
        if state.status != _RESERVED:
            raise InvalidTransitionError(
                f"cannot {action} step {step!r}: already {state.status}"
            )
        return state

    def reconcile(self) -> ReconciliationReport:
        """Replay the audit log and compare it with the live balances."""
        problems: list[str] = []
        holds: dict[str, Decimal] = {}
        open_steps: dict[str, Decimal] = {}
        settled_total = _ZERO
        for entry in self._log:
            if entry.action == "reserve":
                if entry.step_id in holds:
                    problems.append(f"duplicate reserve for {entry.step_id!r}")
                holds[entry.step_id] = entry.hold
                open_steps[entry.step_id] = entry.hold
            elif entry.action in ("settle", "release"):
                if open_steps.pop(entry.step_id, None) is None:
                    problems.append(f"{entry.action} without open hold {entry.step_id!r}")
                if entry.hold != holds.get(entry.step_id):
                    problems.append(f"hold mismatch for {entry.step_id!r}")
                if entry.settled + entry.released != entry.hold:
                    problems.append(f"unbalanced entry for {entry.step_id!r}")
                settled_total += entry.settled
            else:
                problems.append(f"unknown action {entry.action!r}")

        snap = self.snapshot()
        if sum(open_steps.values(), _ZERO) != snap.reserved:
            problems.append("reserved balance does not match open holds")
        if settled_total != snap.settled:
            problems.append("settled balance does not match audit log")
        if snap.cap - snap.reserved - snap.settled != snap.available:
            problems.append("available balance does not match cap")
        if snap.available < 0:
            problems.append("negative available balance")
        return ReconciliationReport(ok=not problems, problems=tuple(problems))
