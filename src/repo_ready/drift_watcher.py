"""Readiness drift watcher: flag regressions introduced between two commits.

``compare_snapshots`` takes a *base* readiness snapshot (for example from the
target branch) and a *head* snapshot (from the change under review) and
reports what got worse, so CI can fail only on newly introduced problems.

A snapshot is a :class:`repo_ready.models.Report`, or a mapping shaped like
``Report.to_dict()``::

    {
        "status": "WARN",                      # optional
        "score": 87.5,                         # optional, any finite number
        "findings": [
            {"id": "lock-missing", "severity": "WARN",
             "message": "no lockfile", "evidence": ["pyproject.toml"]},
        ],
    }

Findings are matched by ``id``, sorted ``evidence`` and ``message``; severity
is excluded from the key so a finding that changes severity is reported as
escalated rather than as new.  When a snapshot holds several findings with
the same key, the worst severity wins.

A regression is any of:

- a new finding at or above the ``fail_on`` severity;
- an existing finding escalated to at or above ``fail_on``;
- an overall status that got worse (``PASS``/``SKIP`` < ``WARN`` < ``FAIL``);
- a score drop larger than ``max_score_drop`` (only when both snapshots
  carry a score).

Results are sorted so identical inputs always produce an identical
``DriftReport``.  Error messages name the offending field but never echo its
value.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .models import FAIL, PASS, SEVERITIES, SKIP, WARN, Report

__all__ = [
    "DriftFinding",
    "DriftReport",
    "SeverityChange",
    "compare_snapshots",
]

_RANK = {SKIP: 0, PASS: 0, WARN: 1, FAIL: 2}

FindingKey = tuple[str, tuple[str, ...], str]


@dataclass(frozen=True)
class DriftFinding:
    """A finding present in only one of the two snapshots."""

    id: str
    severity: str
    message: str
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class SeverityChange:
    """A finding present in both snapshots whose severity changed."""

    id: str
    message: str
    evidence: tuple[str, ...]
    before: str
    after: str


@dataclass(frozen=True)
class DriftReport:
    """Every difference between a base and a head readiness snapshot.

    ``new_findings``/``escalated`` hold only changes at or above the
    ``fail_on`` severity; ``resolved``/``improved`` hold base problems that
    disappeared or got less severe.  All tuples are sorted by id, evidence
    and message.
    """

    new_findings: tuple[DriftFinding, ...]
    escalated: tuple[SeverityChange, ...]
    resolved: tuple[DriftFinding, ...]
    improved: tuple[SeverityChange, ...]
    status_before: str
    status_after: str
    score_before: float | None
    score_after: float | None
    score_regressed: bool

    @property
    def status_regressed(self) -> bool:
        return _RANK[self.status_after] > _RANK[self.status_before]

    @property
    def regressed(self) -> bool:
        """True when CI should fail because the head introduced a regression."""
        return bool(
            self.new_findings
            or self.escalated
            or self.status_regressed
            or self.score_regressed
        )

    @property
    def exit_code(self) -> int:
        """Process exit code for CI gating: ``1`` on regression, else ``0``."""
        return 1 if self.regressed else 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view including the derived flags."""
        return {
            "regressed": self.regressed,
            "status": {
                "before": self.status_before,
                "after": self.status_after,
                "regressed": self.status_regressed,
            },
            "score": {
                "before": self.score_before,
                "after": self.score_after,
                "regressed": self.score_regressed,
            },
            "new_findings": [_finding_dict(f) for f in self.new_findings],
            "escalated": [_change_dict(c) for c in self.escalated],
            "resolved": [_finding_dict(f) for f in self.resolved],
            "improved": [_change_dict(c) for c in self.improved],
        }


def compare_snapshots(
    base: Report | Mapping[str, Any],
    head: Report | Mapping[str, Any],
    *,
    fail_on: str = WARN,
    max_score_drop: float = 0.0,
) -> DriftReport:
    """Compare ``base`` and ``head`` snapshots and return a ``DriftReport``.

    ``fail_on`` is ``WARN`` (default) or ``FAIL`` and sets the lowest
    severity that counts as a regression for new or escalated findings.
    ``max_score_drop`` is the non-negative score decrease tolerated before
    the score counts as regressed.

    Raises ``TypeError`` or ``ValueError`` for malformed snapshots or options.
    """
    if fail_on not in (WARN, FAIL):
        raise ValueError("fail_on must be 'WARN' or 'FAIL'")
    if not _is_number(max_score_drop) or max_score_drop < 0:
        raise ValueError("max_score_drop must be a finite non-negative number")
    threshold = _RANK[fail_on]

    base_data = _snapshot_mapping(base, "base")
    head_data = _snapshot_mapping(head, "head")
    base_findings = _parse_findings(base_data, "base")
    head_findings = _parse_findings(head_data, "head")

    new_findings: list[DriftFinding] = []
    escalated: list[SeverityChange] = []
    resolved: list[DriftFinding] = []
    improved: list[SeverityChange] = []

    for key in sorted(base_findings.keys() | head_findings.keys()):
        before = base_findings.get(key)
        after = head_findings.get(key)
        if before is None:
            if _RANK[after] >= threshold:
                new_findings.append(DriftFinding(key[0], after, key[2], key[1]))
        elif after is None:
            if _RANK[before] > 0:
                resolved.append(DriftFinding(key[0], before, key[2], key[1]))
        elif _RANK[after] > _RANK[before]:
            if _RANK[after] >= threshold:
                escalated.append(SeverityChange(key[0], key[2], key[1], before, after))
        elif _RANK[after] < _RANK[before]:
            improved.append(SeverityChange(key[0], key[2], key[1], before, after))

    score_before = _parse_score(base_data, "base")
    score_after = _parse_score(head_data, "head")
    score_regressed = (
        score_before is not None
        and score_after is not None
        and score_before - score_after > max_score_drop
    )

    return DriftReport(
        new_findings=tuple(new_findings),
        escalated=tuple(escalated),
        resolved=tuple(resolved),
        improved=tuple(improved),
        status_before=_parse_status(base_data, base_findings, "base"),
        status_after=_parse_status(head_data, head_findings, "head"),
        score_before=score_before,
        score_after=score_after,
        score_regressed=score_regressed,
    )


def _snapshot_mapping(snapshot: object, label: str) -> Mapping[str, Any]:
    if isinstance(snapshot, Report):
        return snapshot.to_dict()
    if not isinstance(snapshot, Mapping):
        raise TypeError(f"{label} snapshot must be a Report or a mapping")
    return snapshot


def _parse_findings(data: Mapping[str, Any], label: str) -> dict[FindingKey, str]:
    raw = data.get("findings", ())
    if not isinstance(raw, (list, tuple)):
        raise TypeError(f"{label} 'findings' must be a list")
    findings: dict[FindingKey, str] = {}
    for item in raw:
        key, severity = _parse_finding(item, label)
        current = findings.get(key)
        if current is None or _RANK[severity] > _RANK[current]:
            findings[key] = severity
    return findings


def _parse_finding(item: object, label: str) -> tuple[FindingKey, str]:
    if not isinstance(item, Mapping):
        raise TypeError(f"{label} findings must be mappings")
    finding_id = item.get("id")
    if not isinstance(finding_id, str) or not finding_id.strip():
        raise ValueError(f"{label} finding 'id' must be a non-empty string")
    severity = item.get("severity")
    if severity not in SEVERITIES:
        raise ValueError(f"{label} finding 'severity' must be one of {SEVERITIES}")
    message = item.get("message", "")
    if not isinstance(message, str):
        raise TypeError(f"{label} finding 'message' must be a string")
    evidence = item.get("evidence", ())
    if isinstance(evidence, str):
        evidence = (evidence,)
    if not isinstance(evidence, (list, tuple)) or not all(
        isinstance(path, str) for path in evidence
    ):
        raise TypeError(f"{label} finding 'evidence' must be a list of strings")
    key = (finding_id.strip(), tuple(sorted(set(evidence))), message.strip())
    return key, severity


def _parse_status(
    data: Mapping[str, Any], findings: dict[FindingKey, str], label: str
) -> str:
    status = data.get("status")
    if status is None:
        severities = set(findings.values())
        for severity in (FAIL, WARN, PASS):
            if severity in severities:
                return severity
        return SKIP if severities else PASS
    if status not in SEVERITIES:
        raise ValueError(f"{label} 'status' must be one of {SEVERITIES}")
    return status


def _parse_score(data: Mapping[str, Any], label: str) -> float | None:
    score = data.get("score")
    if score is None:
        return None
    if not _is_number(score):
        raise ValueError(f"{label} 'score' must be a finite number")
    return float(score)


def _is_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _finding_dict(finding: DriftFinding) -> dict[str, Any]:
    return {
        "id": finding.id,
        "severity": finding.severity,
        "message": finding.message,
        "evidence": list(finding.evidence),
    }


def _change_dict(change: SeverityChange) -> dict[str, Any]:
    return {
        "id": change.id,
        "message": change.message,
        "evidence": list(change.evidence),
        "before": change.before,
        "after": change.after,
    }
