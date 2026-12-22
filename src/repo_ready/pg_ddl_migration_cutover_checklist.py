"""Evaluate pre-cutover readiness gates for a PostgreSQL DDL migration.

:func:`evaluateCutoverChecklist` takes a cutover plan, a mapping with:

- ``write_fence_seconds``: the planned duration, in seconds, of the write
  fence that blocks writes while traffic moves to the new schema; a finite
  non-negative number;
- ``parity``: a list or tuple of per-table parity records, each a mapping
  with a non-blank ``table`` name, a hex ``source_hash`` and a hex
  ``target_hash`` (``None`` while the target hash is still pending);
- ``rollback_target``: a mapping with a boolean ``reachable`` flag and a
  finite non-negative ``replication_lag_seconds`` (``None`` when unknown).

Three gates are evaluated, always in this order:

- ``write_fence``: fails when the fence exceeds ``max_write_fence_seconds``
  and warns when it uses more than ``warn_ratio`` of that budget;
- ``parity_hash``: fails when no tables are recorded, when any source and
  target hashes differ, or when any target hash is still pending;
- ``rollback_target``: fails when the target is unreachable or lags more
  than ``max_rollback_lag_seconds``, and warns when the lag is unknown or
  uses more than ``warn_ratio`` of that budget.

The verdict is ``no_go`` when any gate fails, ``go_with_warnings`` when any
gate warns and ``go`` otherwise. Malformed plans raise :class:`TypeError` or
:class:`ValueError` instead of producing a verdict. Only the Python standard
library is used and parity tables are reported in sorted order, so results
are fully deterministic.
"""

from __future__ import annotations

import math
import string
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["GATES", "STATUSES", "VERDICTS", "CutoverChecklist", "GateResult", "evaluateCutoverChecklist"]

PASS = "pass"
WARN = "warn"
FAIL = "fail"

# Gate statuses from best to worst.
STATUSES = (PASS, WARN, FAIL)

# Gate identifiers in the order they are evaluated and reported.
GATES = ("write_fence", "parity_hash", "rollback_target")

# Verdicts keyed by the worst gate status.
VERDICTS = {PASS: "go", WARN: "go_with_warnings", FAIL: "no_go"}

_HEX_DIGITS = frozenset(string.hexdigits)


@dataclass(frozen=True)
class GateResult:
    """The outcome of one readiness gate; ``messages`` explain any warning or failure."""

    gate: str
    status: str
    messages: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"gate": self.gate, "status": self.status, "messages": list(self.messages)}


@dataclass(frozen=True)
class CutoverChecklist:
    """All gate results in ``GATES`` order plus the overall ``verdict``."""

    gates: tuple[GateResult, ...]
    verdict: str

    @property
    def ready(self) -> bool:
        """True unless a gate failed."""
        return self.verdict != VERDICTS[FAIL]

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "ready": self.ready, "gates": [gate.to_dict() for gate in self.gates]}


def _seconds(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


def _budget(value: object, name: str) -> float:
    seconds = _seconds(value, name)
    if seconds == 0:
        raise ValueError(f"{name} must be positive")
    return seconds


def _hex_hash(value: object, name: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value or not set(value) <= _HEX_DIGITS:
        raise ValueError(f"{name} must be a non-empty hex string")
    return value.lower()


def _mapping(value: object, name: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _budget_status(used: float, budget: float, warn_ratio: float) -> str:
    if used > budget:
        return FAIL
    if used > budget * warn_ratio:
        return WARN
    return PASS


def _write_fence_gate(seconds: float, budget: float, warn_ratio: float) -> GateResult:
    status = _budget_status(seconds, budget, warn_ratio)
    if status == FAIL:
        messages = (f"write fence of {seconds:g}s exceeds the {budget:g}s budget",)
    elif status == WARN:
        messages = (f"write fence of {seconds:g}s uses more than {warn_ratio:.0%} of the {budget:g}s budget",)
    else:
        messages = ()
    return GateResult("write_fence", status, messages)


def _parity_gate(records: object) -> GateResult:
    if not isinstance(records, (list, tuple)):
        raise TypeError("parity must be a list or tuple")
    hashes: dict[str, tuple[str, str | None]] = {}
    for index, record in enumerate(records):
        record = _mapping(record, f"parity[{index}]")
        table = record.get("table")
        if not isinstance(table, str) or not table.strip():
            raise ValueError(f"parity[{index}].table must be a non-blank string")
        if table in hashes:
            raise ValueError(f"parity[{index}] repeats table {table!r}")
        source = _hex_hash(record.get("source_hash"), f"parity[{index}].source_hash")
        target = _hex_hash(record.get("target_hash"), f"parity[{index}].target_hash", optional=True)
        hashes[table] = (source, target)

    if not hashes:
        return GateResult("parity_hash", FAIL, ("no parity hashes recorded",))
    messages = []
    for table in sorted(hashes):
        source, target = hashes[table]
        if target is None:
            messages.append(f"table {table!r} target hash is still pending")
        elif source != target:
            messages.append(f"table {table!r} source and target hashes differ")
    return GateResult("parity_hash", FAIL if messages else PASS, tuple(messages))


def _rollback_gate(target: object, budget: float, warn_ratio: float) -> GateResult:
    target = _mapping(target, "rollback_target")
    reachable = target.get("reachable")
    if not isinstance(reachable, bool):
        raise TypeError("rollback_target.reachable must be a boolean")
    raw_lag = target.get("replication_lag_seconds")
    lag = None if raw_lag is None else _seconds(raw_lag, "rollback_target.replication_lag_seconds")

    if not reachable:
        return GateResult("rollback_target", FAIL, ("rollback target is unreachable",))
    if lag is None:
        return GateResult("rollback_target", WARN, ("rollback target replication lag is unknown",))
    status = _budget_status(lag, budget, warn_ratio)
    if status == FAIL:
        messages = (f"rollback target lags {lag:g}s, over the {budget:g}s budget",)
    elif status == WARN:
        messages = (f"rollback target lags {lag:g}s, more than {warn_ratio:.0%} of the {budget:g}s budget",)
    else:
        messages = ()
    return GateResult("rollback_target", status, messages)


def evaluateCutoverChecklist(
    plan: object,
    *,
    max_write_fence_seconds: float = 30.0,
    max_rollback_lag_seconds: float = 5.0,
    warn_ratio: float = 0.8,
) -> CutoverChecklist:
    """Evaluate the write-fence, parity-hash and rollback-target gates of ``plan``.

    Raises:
        TypeError: When ``plan`` or one of its fields has the wrong type.
        ValueError: When a field or threshold is out of range, a hash is not
            hex, or a parity table is repeated.
    """
    plan = _mapping(plan, "plan")
    fence_budget = _budget(max_write_fence_seconds, "max_write_fence_seconds")
    lag_budget = _budget(max_rollback_lag_seconds, "max_rollback_lag_seconds")
    ratio = _seconds(warn_ratio, "warn_ratio")
    if ratio > 1:
        raise ValueError("warn_ratio must be between 0 and 1")

    gates = (
        _write_fence_gate(_seconds(plan.get("write_fence_seconds"), "write_fence_seconds"), fence_budget, ratio),
        _parity_gate(plan.get("parity")),
        _rollback_gate(plan.get("rollback_target"), lag_budget, ratio),
    )
    worst = max((gate.status for gate in gates), key=STATUSES.index)
    return CutoverChecklist(gates, VERDICTS[worst])
