"""Schema validator for internal harness execution telemetry records.

A record is a mapping with these required fields:

``record_id``       non-empty string
``repo_visibility`` ``"public repo"`` or ``"private repo"``
``outcome``         ``"Graded"``, ``"failed"`` or ``"timeout"``
``duration_s``      finite number, ``>= 0``
``turns``           integer, ``>= 0``
``cost_known``      bool
``cost_ticks``      finite number ``>= 0`` when ``cost_known`` is true, and
                    ``None`` when it is false

Unknown-cost honesty: a record that does not know its cost must say so with
``cost_known=False`` and ``cost_ticks=None``; reporting ``0`` as a stand-in
for an unknown cost is a violation.  Booleans are never accepted as numbers
and ``NaN``/``inf`` are rejected.  Output is deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

VISIBILITIES = ("public repo", "private repo")
OUTCOMES = ("Graded", "failed", "timeout")
REQUIRED_FIELDS = (
    "record_id",
    "repo_visibility",
    "outcome",
    "duration_s",
    "turns",
    "cost_known",
    "cost_ticks",
)


@dataclass(frozen=True)
class TelemetryIssue:
    """One validation problem, tied to a record index and field."""

    index: int
    field: str
    message: str


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating one or more records."""

    valid: bool
    issues: tuple[TelemetryIssue, ...]
    records_checked: int


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_finite_nonneg(value: Any, field: str, index: int) -> list[TelemetryIssue]:
    if not _is_number(value):
        return [TelemetryIssue(index, field, f"{field} must be a number")]
    if not math.isfinite(value):
        return [TelemetryIssue(index, field, f"{field} must be finite")]
    if value < 0:
        return [TelemetryIssue(index, field, f"{field} must be >= 0")]
    return []


def validate_record(record: object, index: int = 0) -> tuple[TelemetryIssue, ...]:
    """Return the issues found in a single telemetry record."""
    if not isinstance(record, Mapping):
        return (TelemetryIssue(index, "", "record must be a mapping"),)
    issues: list[TelemetryIssue] = []
    for name in REQUIRED_FIELDS:
        if name not in record:
            issues.append(TelemetryIssue(index, name, f"missing required field {name}"))
    if issues:
        return tuple(issues)

    rid = record["record_id"]
    if not isinstance(rid, str) or not rid.strip():
        issues.append(TelemetryIssue(index, "record_id", "record_id must be a non-empty string"))
    if record["repo_visibility"] not in VISIBILITIES:
        issues.append(
            TelemetryIssue(
                index, "repo_visibility", "repo_visibility must be 'public repo' or 'private repo'"
            )
        )
    if record["outcome"] not in OUTCOMES:
        issues.append(
            TelemetryIssue(index, "outcome", "outcome must be one of: " + ", ".join(OUTCOMES))
        )
    issues.extend(_check_finite_nonneg(record["duration_s"], "duration_s", index))

    turns = record["turns"]
    if not isinstance(turns, int) or isinstance(turns, bool):
        issues.append(TelemetryIssue(index, "turns", "turns must be an integer"))
    elif turns < 0:
        issues.append(TelemetryIssue(index, "turns", "turns must be >= 0"))

    known = record["cost_known"]
    cost = record["cost_ticks"]
    if not isinstance(known, bool):
        issues.append(TelemetryIssue(index, "cost_known", "cost_known must be a bool"))
    elif known:
        issues.extend(_check_finite_nonneg(cost, "cost_ticks", index))
    elif cost is not None:
        issues.append(
            TelemetryIssue(index, "cost_ticks", "cost_ticks must be None when cost_known is false")
        )
    return tuple(issues)


def validate_records(records: Iterable[object]) -> ValidationResult:
    """Validate many records; issues are ordered by record index then field order."""
    issues: list[TelemetryIssue] = []
    count = 0
    for index, record in enumerate(records):
        count += 1
        issues.extend(validate_record(record, index))
    return ValidationResult(valid=not issues, issues=tuple(issues), records_checked=count)
