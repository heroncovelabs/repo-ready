"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Pure standard library.  A :class:`WorkflowCostLedger` tracks one workflow
budget cap (``workflow_cap_usd``) and, per step:

- a *reservation hold*: an amount set aside before the step runs;
- a *settlement*: the actual charge, which may be lower than the hold, in
  which case the difference is released back to the budget.

All money is :class:`decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``.  Floats are rejected.

Invariants:

- ``reserved`` is the sum of holds that are not yet settled;
- ``settled`` is the sum of actual charges;
- ``available = cap - reserved - settled``, never negative;
- a reservation is refused when it would push ``reserved + settled`` past the
  cap.

Every mutation appends an :class:`AuditEntry` with a sequence number, so the
audit log is ordered and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "CENT",
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepRecord",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")

_STEP_STATUSES = ("reserved", "settled")


class LedgerError(ValueError):
    """Raised for invalid amounts, duplicate steps, unknown steps and over-budget requests."""


def to_cents(value: object, *, field_name: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded to whole cents.

    Accepts ``Decimal``, ``int`` and ``str`` (a plain decimal literal).  Floats
    and booleans are rejected because they cannot be exact.  Values are rounded
    half-up to cents.  Negative values raise :class:`LedgerError`.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{field_name} must be a Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise LedgerError(f"{field_name} must not be empty")
        try:
            amount = Decimal(text)
        except InvalidOperation as exc:
            raise LedgerError(f"{field_name} is not a valid decimal: {value!r}") from exc
    elif isinstance(value, int):
        amount = Decimal(value)
    else:
        amount = value
    if not amount.is_finite():
        raise LedgerError(f"{field_name} must be finite")
    if amount < 0:
        raise LedgerError(f"{field_name} must not be negative: {amount}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class StepRecord:
    """A step's hold and, once settled, its actual charge and released remainder."""

    step_id: str
    status: str
    reserved: Decimal
    settled: Decimal | None
    released: Decimal


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances; all values are cent-quantized Decimals."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger event."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal


@dataclass
class WorkflowCostLedger:
    """Budget ledger for a single workflow.

    ``workflow_cap_usd`` is the total budget.  Steps are reserved with
    :meth:`reserve`, then closed with :meth:`settle` (actual charge, possibly
    less than the hold) or :meth:`release` (cancel the hold entirely).
    """

    workflow_cap_usd: object
    _cap: Decimal = field(init=False, repr=False)
    _steps: dict = field(init=False, default_factory=dict, repr=False)
    _audit: list = field(init=False, default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._cap = to_cents(self.workflow_cap_usd, field_name="workflow_cap_usd")

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _check_step_id(step_id: object) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        return step_id.strip()

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
            )
        )

    def _reserved_total(self) -> Decimal:
        total = Decimal("0.00")
        for record in self._steps.values():
            if record["status"] == "reserved":
                total += record["reserved"]
        return total.quantize(CENT, rounding=ROUND_HALF_UP)

    def _settled_total(self) -> Decimal:
        total = Decimal("0.00")
        for record in self._steps.values():
            if record["status"] == "settled":
                total += record["settled"]
        return total.quantize(CENT, rounding=ROUND_HALF_UP)

    # --------------------------------------------------------------- mutators
    def reserve(self, step_id: object, amount: object) -> StepRecord:
        """Place a hold of ``amount`` for ``step_id``.

        Raises :class:`LedgerError` for an invalid id or amount, a duplicate
        step, or when the hold would take ``reserved + settled`` past the cap.
        """
        sid = self._check_step_id(step_id)
        hold = to_cents(amount, field_name="amount")
        if sid in self._steps:
            raise LedgerError(f"step {sid!r} already has a reservation")
        committed = self._reserved_total() + self._settled_total()
        if committed + hold > self._cap:
            raise LedgerError(
                f"reservation of {hold} for step {sid!r} exceeds the workflow cap "
                f"(available {self._cap - committed})"
            )
        self._steps[sid] = {
            "status": "reserved",
            "reserved": hold,
            "settled": None,
            "released": Decimal("0.00"),
        }
        self._record("reserve", sid, hold)
        return self._step_record(sid)

    def settle(self, step_id: object, actual: object) -> StepRecord:
        """Settle a reserved step with its ``actual`` charge.

        The actual charge must not exceed the hold.  The difference is released
        back to the budget.  Raises :class:`LedgerError` for an unreserved or
        already settled step, or when ``actual`` exceeds the hold.
        """
        sid = self._check_step_id(step_id)
        charge = to_cents(actual, field_name="actual")
        record = self._steps.get(sid)
        if record is None:
            raise LedgerError(f"cannot settle step {sid!r}: no reservation")
        if record["status"] != "reserved":
            raise LedgerError(f"step {sid!r} is already settled")
        if charge > record["reserved"]:
            raise LedgerError(
                f"actual {charge} exceeds reserved {record['reserved']} for step {sid!r}"
            )
        record["status"] = "settled"
        record["settled"] = charge
        record["released"] = record["reserved"] - charge
        self._record("settle", sid, charge)
        if record["released"] > 0:
            self._record("release", sid, record["released"])
        return self._step_record(sid)

    def release(self, step_id: object) -> StepRecord:
        """Cancel an open reservation, returning the whole hold to the budget.

        Raises :class:`LedgerError` for an unknown or already settled step.
        """
        sid = self._check_step_id(step_id)
        record = self._steps.get(sid)
        if record is None:
            raise LedgerError(f"cannot release step {sid!r}: no reservation")
        if record["status"] != "reserved":
            raise LedgerError(f"step {sid!r} is already settled")
        record["status"] = "settled"
        record["settled"] = Decimal("0.00")
        record["released"] = record["reserved"]
        self._record("release", sid, record["reserved"])
        return self._step_record(sid)

    # ---------------------------------------------------------------- readers
    def _step_record(self, sid: str) -> StepRecord:
        record = self._steps[sid]
        return StepRecord(
            step_id=sid,
            status=record["status"],
            reserved=record["reserved"],
            settled=record["settled"],
            released=record["released"],
        )

    def step(self, step_id: object) -> StepRecord:
        """Return the record for ``step_id``; raises :class:`LedgerError` if unknown."""
        sid = self._check_step_id(step_id)
        if sid not in self._steps:
            raise LedgerError(f"unknown step {sid!r}")
        return self._step_record(sid)

    def steps(self) -> tuple[StepRecord, ...]:
        """All step records, sorted by step id."""
        return tuple(self._step_record(sid) for sid in sorted(self._steps))

    def snapshot(self) -> BalanceSnapshot:
        """Current cap, reserved, settled and available balances."""
        reserved = self._reserved_total()
        settled = self._settled_total()
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Audit entries in the order they were recorded."""
        return tuple(self._audit)

    def reconcile(self) -> bool:
        """Check that the snapshot and per-step records agree.

        Returns ``True`` when ``available + reserved + settled == cap`` and the
        totals match the per-step sums; raises :class:`LedgerError` otherwise.
        """
        snap = self.snapshot()
        if snap.available + snap.reserved + snap.settled != snap.cap:
            raise LedgerError("balances do not reconcile with the workflow cap")
        if snap.available < 0:
            raise LedgerError("available balance is negative")
        for record in self.steps():
            if record.status == "settled":
                if record.settled + record.released != record.reserved:
                    raise LedgerError(
                        f"step {record.step_id!r} holds do not reconcile with its charge and release"
                    )
        return True
